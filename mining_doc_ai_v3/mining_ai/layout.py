from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import fitz
import numpy as np

from .schema import BBox, CellRecord, OCRWord
from .utils import normalize_text, safe_filename, sha256_file


@dataclass
class PageImage:
    source_file: Path
    document_id: str
    page_index: int
    image_path: Path
    width: int
    height: int


@dataclass
class GridDetection:
    x_lines: list[int]
    y_lines: list[int]
    confidence: float
    method: str = "morphology"

    @property
    def rows(self) -> int:
        return max(0, len(self.y_lines) - 1)

    @property
    def cols(self) -> int:
        return max(0, len(self.x_lines) - 1)


def render_document(path: str | Path, out_dir: str | Path, dpi: int = 300) -> list[PageImage]:
    path = Path(path).expanduser().resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    document_id = f"{safe_filename(path.stem)}-{sha256_file(path)[:12]}"
    pages: list[PageImage] = []

    if path.suffix.lower() == ".pdf":
        doc = fitz.open(path)
        scale = dpi / 72.0
        matrix = fitz.Matrix(scale, scale)
        for idx, page in enumerate(doc):
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            image_path = out_dir / f"{document_id}_p{idx + 1:03d}.png"
            pix.save(str(image_path))
            pages.append(PageImage(path, document_id, idx, image_path, pix.width, pix.height))
        doc.close()
    else:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"이미지를 읽지 못했습니다: {path}")
        h, w = image.shape[:2]
        image_path = out_dir / f"{document_id}_p001.png"
        cv2.imwrite(str(image_path), image)
        pages.append(PageImage(path, document_id, 0, image_path, w, h))
    return pages


def estimate_skew_angle(image: np.ndarray) -> float:
    # Hough transform on a bounded preview; the angle is scale invariant and this
    # keeps 27-page 300-DPI batches responsive.
    preview = image
    h0, w0 = image.shape[:2]
    scale = min(1.0, 1600.0 / max(h0, w0))
    if scale < 1.0:
        preview = cv2.resize(image, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    lines = cv2.HoughLinesP(
        bw,
        rho=1,
        theta=np.pi / 180,
        threshold=max(80, preview.shape[1] // 8),
        minLineLength=max(100, preview.shape[1] // 4),
        maxLineGap=20,
    )
    if lines is None:
        return 0.0
    angles: list[float] = []
    for line in lines:
        x1, y1, x2, y2 = map(float, line)
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if -12.0 <= angle <= 12.0:
            angles.append(angle)
    return float(np.median(angles)) if angles else 0.0


def deskew_image(image: np.ndarray) -> np.ndarray:
    angle = estimate_skew_angle(image)
    if abs(angle) < 0.15:
        return image
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
    image = deskew_image(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    # The supplied scans are already clean. Avoid heavy denoising because it is slow
    # and may erase faint pencil strokes.
    return enhanced


def _cluster_positions(values: Iterable[int], gap: int = 6) -> list[int]:
    values = sorted(set(int(v) for v in values))
    if not values:
        return []
    groups: list[list[int]] = [[values[0]]]
    for value in values[1:]:
        if value - groups[-1][-1] <= gap:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [int(round(float(np.mean(group)))) for group in groups]


def detect_table_grid(
    image: np.ndarray,
    min_horizontal_line_ratio: float = 0.32,
    min_vertical_line_ratio: float = 0.28,
    line_cluster_gap_px: int = 6,
) -> GridDetection | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )
    h, w = binary.shape
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, int(w * 0.055)), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, int(h * 0.035))))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)

    x_candidates: list[int] = []
    contours, _ = cv2.findContours(vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, ww, hh = cv2.boundingRect(contour)
        if hh >= h * min_vertical_line_ratio and ww <= max(18, w * 0.02):
            x_candidates.append(x + ww // 2)

    y_candidates: list[int] = []
    contours, _ = cv2.findContours(horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, ww, hh = cv2.boundingRect(contour)
        if ww >= w * min_horizontal_line_ratio and hh <= max(18, h * 0.02):
            y_candidates.append(y + hh // 2)

    x_lines = _cluster_positions(x_candidates, line_cluster_gap_px)
    y_lines = _cluster_positions(y_candidates, line_cluster_gap_px)
    # Scanned table rules often appear as 2-10 px double lines. Handwritten vertical
    # strokes can also produce a near-duplicate. Merge positions much closer than a
    # legitimate narrow table column.
    x_lines = _cluster_positions(x_lines, max(line_cluster_gap_px, int(w * 0.012)))
    y_lines = _cluster_positions(y_lines, max(line_cluster_gap_px, int(h * 0.004)))
    if len(x_lines) < 4 or len(y_lines) < 4:
        return None

    # The dominant table is the widest/longest connected region. Remove isolated signature boxes.
    def longest_dense_run(lines: list[int], max_gap: float) -> list[int]:
        best: list[int] = []
        current: list[int] = [lines[0]]
        for value in lines[1:]:
            if value - current[-1] <= max_gap:
                current.append(value)
            else:
                if len(current) > len(best):
                    best = current
                current = [value]
        if len(current) > len(best):
            best = current
        return best

    # Horizontal rows are naturally dense; the top approval box is separated from the main table.
    y_lines = longest_dense_run(y_lines, max(85.0, h * 0.065))
    # Vertical lines may be far apart because of the wide note column, so preserve the widest main set.
    x_lines = [x for x in x_lines if x < int(w * 0.98)]
    if len(y_lines) < 4 or len(x_lines) < 4:
        return None

    confidence = min(1.0, (len(x_lines) / 7.0) * 0.45 + (len(y_lines) / 25.0) * 0.55)
    return GridDetection(x_lines=x_lines, y_lines=y_lines, confidence=confidence)


def _join_words(words: list[OCRWord]) -> tuple[str, float]:
    if not words:
        return "", 0.0
    words = sorted(words, key=lambda w: (w.bbox.cy, w.bbox.x1))
    lines: list[list[OCRWord]] = []
    for word in words:
        if not lines:
            lines.append([word])
            continue
        median_h = np.median([w.bbox.height for w in lines[-1]]) if lines[-1] else word.bbox.height
        if abs(word.bbox.cy - np.mean([w.bbox.cy for w in lines[-1]])) <= max(8.0, median_h * 0.7):
            lines[-1].append(word)
        else:
            lines.append([word])
    text_lines = [" ".join(w.text for w in sorted(line, key=lambda x: x.bbox.x1)) for line in lines]
    text = normalize_text("\n".join(text_lines))
    total_area = sum(max(w.bbox.area, 1.0) for w in words)
    confidence = sum(w.confidence * max(w.bbox.area, 1.0) for w in words) / total_area
    return text, float(confidence)


def assign_words_to_grid(
    page: PageImage,
    words: list[OCRWord],
    grid: GridDetection,
    crop_dir: str | Path,
    inner_margin: int = 5,
) -> list[CellRecord]:
    image = cv2.imread(str(page.image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"페이지 이미지를 읽지 못했습니다: {page.image_path}")
    crop_dir = Path(crop_dir)
    crop_dir.mkdir(parents=True, exist_ok=True)
    cells: list[CellRecord] = []

    for row in range(len(grid.y_lines) - 1):
        for col in range(len(grid.x_lines) - 1):
            x1, x2 = grid.x_lines[col], grid.x_lines[col + 1]
            y1, y2 = grid.y_lines[row], grid.y_lines[row + 1]
            bbox = BBox(x1, y1, x2, y2)
            assigned = [
                word
                for word in words
                if bbox.x1 - 2 <= word.bbox.cx <= bbox.x2 + 2
                and bbox.y1 - 2 <= word.bbox.cy <= bbox.y2 + 2
            ]
            text, confidence = _join_words(assigned)
            cx1 = max(0, x1 + inner_margin)
            cy1 = max(0, y1 + inner_margin)
            cx2 = min(image.shape[1], x2 - inner_margin)
            cy2 = min(image.shape[0], y2 - inner_margin)
            crop_path = crop_dir / f"p{page.page_index + 1:03d}_r{row:03d}_c{col:02d}.png"
            if cx2 > cx1 and cy2 > cy1:
                cv2.imwrite(str(crop_path), image[cy1:cy2, cx1:cx2])
            cells.append(
                CellRecord(
                    document_id=page.document_id,
                    source_file=str(page.source_file),
                    page_index=page.page_index,
                    page_width=page.width,
                    page_height=page.height,
                    row=row,
                    col=col,
                    bbox=bbox,
                    raw_text=text,
                    raw_confidence=confidence,
                    crop_path=str(crop_path),
                    page_image_path=str(page.image_path),
                    selected_text=text,
                    final_text=text,
                    metadata={"grid_confidence": grid.confidence, "grid_method": grid.method, "inside_grid": True},
                )
            )

    # Preserve title/date/approval/footer OCR instead of silently dropping words that
    # fall outside the main table. They are represented as line-level metadata cells.
    table_box = BBox(grid.x_lines[0], grid.y_lines[0], grid.x_lines[-1], grid.y_lines[-1])
    outside = [w for w in words if not (table_box.x1 <= w.bbox.cx <= table_box.x2 and table_box.y1 <= w.bbox.cy <= table_box.y2)]
    outside.sort(key=lambda w: (w.bbox.cy, w.bbox.x1))
    line_groups: list[list[OCRWord]] = []
    for word in outside:
        if not line_groups:
            line_groups.append([word])
            continue
        median_h = float(np.median([w.bbox.height for w in line_groups[-1]]))
        if abs(word.bbox.cy - float(np.mean([w.bbox.cy for w in line_groups[-1]]))) <= max(10.0, median_h * 0.75):
            line_groups[-1].append(word)
        else:
            line_groups.append([word])
    for offset, group in enumerate(line_groups):
        text, confidence = _join_words(group)
        if not text:
            continue
        bbox = BBox(
            min(w.bbox.x1 for w in group),
            min(w.bbox.y1 for w in group),
            max(w.bbox.x2 for w in group),
            max(w.bbox.y2 for w in group),
        )
        region = "header" if bbox.cy < table_box.y1 else "footer"
        row = grid.rows + offset
        crop_path = crop_dir / f"p{page.page_index + 1:03d}_meta_{region}_{offset:02d}.png"
        x1, y1, x2, y2 = bbox.as_int()
        pad = inner_margin
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(image.shape[1], x2 + pad), min(image.shape[0], y2 + pad)
        if x2 > x1 and y2 > y1:
            cv2.imwrite(str(crop_path), image[y1:y2, x1:x2])
        cells.append(
            CellRecord(
                document_id=page.document_id,
                source_file=str(page.source_file),
                page_index=page.page_index,
                page_width=page.width,
                page_height=page.height,
                row=row,
                col=0,
                bbox=bbox,
                raw_text=text,
                raw_confidence=confidence,
                crop_path=str(crop_path),
                page_image_path=str(page.image_path),
                selected_text=text,
                final_text=text,
                metadata={"grid_confidence": grid.confidence, "grid_method": grid.method, "inside_grid": False, "outside_region": region},
            )
        )
    return cells


def assign_words_generic(page: PageImage, words: list[OCRWord], crop_dir: str | Path) -> list[CellRecord]:
    if not words:
        return []
    heights = [max(w.bbox.height, 1.0) for w in words]
    tolerance = max(8.0, float(np.median(heights)) * 0.65)
    sorted_words = sorted(words, key=lambda w: (w.bbox.cy, w.bbox.x1))
    rows: list[list[OCRWord]] = []
    for word in sorted_words:
        for row_words in rows:
            if abs(word.bbox.cy - np.mean([w.bbox.cy for w in row_words])) <= tolerance:
                row_words.append(word)
                break
        else:
            rows.append([word])
    rows.sort(key=lambda r: np.mean([w.bbox.cy for w in r]))
    cells: list[CellRecord] = []
    image = cv2.imread(str(page.image_path), cv2.IMREAD_COLOR)
    crop_dir = Path(crop_dir)
    crop_dir.mkdir(parents=True, exist_ok=True)
    for row_idx, row_words in enumerate(rows):
        row_words.sort(key=lambda w: w.bbox.x1)
        for col_idx, word in enumerate(row_words):
            crop_path = crop_dir / f"p{page.page_index + 1:03d}_r{row_idx:03d}_c{col_idx:02d}.png"
            x1, y1, x2, y2 = word.bbox.as_int()
            pad = 5
            x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
            x2, y2 = min(page.width, x2 + pad), min(page.height, y2 + pad)
            cv2.imwrite(str(crop_path), image[y1:y2, x1:x2])
            cells.append(
                CellRecord(
                    document_id=page.document_id,
                    source_file=str(page.source_file),
                    page_index=page.page_index,
                    page_width=page.width,
                    page_height=page.height,
                    row=row_idx,
                    col=col_idx,
                    bbox=word.bbox,
                    raw_text=word.text,
                    raw_confidence=word.confidence,
                    crop_path=str(crop_path),
                    page_image_path=str(page.image_path),
                    selected_text=word.text,
                    final_text=word.text,
                    metadata={"grid_method": "generic"},
                )
            )
    return cells
