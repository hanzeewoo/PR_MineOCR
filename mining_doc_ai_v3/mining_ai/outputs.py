from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import fitz
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .schema import CellRecord
from .utils import safe_filename


def cells_to_grid(cells: list[CellRecord], key: str = "final_text") -> pd.DataFrame:
    if not cells:
        return pd.DataFrame()
    rows = max(c.row for c in cells) + 1
    cols = max(c.col for c in cells) + 1
    grid = [["" for _ in range(cols)] for _ in range(rows)]
    for cell in cells:
        value = getattr(cell, key, "")
        grid[cell.row][cell.col] = value
    return pd.DataFrame(grid)


def write_excel(path: str | Path, pages: dict[int, list[CellRecord]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for page_idx, cells in sorted(pages.items()):
            inside = [c for c in cells if not c.metadata.get("outside_region")]
            meta = [c for c in cells if c.metadata.get("outside_region")]
            sheet_name = f"page_{page_idx + 1:03d}"
            df = cells_to_grid(inside, "final_text")
            df.to_excel(writer, sheet_name=sheet_name, index=False, header=False)
            ws = writer.book[sheet_name]
            ws.freeze_panes = "A2"
            for row in ws.iter_rows():
                for cell in row:
                    cell.alignment = Alignment(vertical="top", wrap_text=True)
            for col_idx in range(1, ws.max_column + 1):
                values = [str(ws.cell(row=r, column=col_idx).value or "") for r in range(1, ws.max_row + 1)]
                width = min(70, max(10, max((len(v) for v in values), default=0) + 2))
                ws.column_dimensions[get_column_letter(col_idx)].width = width
            if ws.max_row >= 1:
                for cell in ws[1]:
                    cell.font = Font(bold=True)
                    cell.fill = PatternFill("solid", fgColor="E8EEF7")
            if meta:
                meta_df = pd.DataFrame([
                    {
                        "region": c.metadata.get("outside_region"),
                        "role": c.role,
                        "text": c.final_text,
                        "raw_text": c.raw_text,
                        "confidence": c.raw_confidence,
                        "x1": c.bbox.x1, "y1": c.bbox.y1, "x2": c.bbox.x2, "y2": c.bbox.y2,
                    }
                    for c in meta
                ])
                meta_df.to_excel(writer, sheet_name=f"page_{page_idx + 1:03d}_meta", index=False)
    return path


def write_json(path: str | Path, pages: dict[int, list[CellRecord]], metadata: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "pages": {
            str(page_idx + 1): [cell.to_dict() for cell in cells]
            for page_idx, cells in sorted(pages.items())
        },
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_audit_csv(path: str | Path, pages: dict[int, list[CellRecord]]) -> Path:
    rows = []
    for page_idx, cells in sorted(pages.items()):
        for cell in cells:
            rows.append(
                {
                    "page": page_idx + 1,
                    "row": cell.row,
                    "col": cell.col,
                    "role": cell.role,
                    "raw_text": cell.raw_text,
                    "raw_confidence": cell.raw_confidence,
                    "gnn_error_probability": cell.gnn_error_probability,
                    "gnn_candidate_index": cell.gnn_candidate_index,
                    "selected_text": cell.selected_text,
                    "llm_used": cell.llm_used,
                    "final_text": cell.final_text,
                    "validation": cell.metadata.get("llm_validation", ""),
                }
            )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def find_korean_font() -> str | None:
    env = os.getenv("KOREAN_FONT_PATH")
    candidates = [
        env,
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKkr-Regular.otf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothicCoding.ttf",
        "C:/Windows/Fonts/malgun.ttf",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(candidate)
    return None


def write_searchable_pdf(
    source_path: str | Path,
    output_path: str | Path,
    pages: dict[int, list[CellRecord]],
) -> tuple[Path | None, str]:
    source_path, output_path = Path(source_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    font_path = find_korean_font()
    if not font_path:
        return None, "Korean font not found; set KOREAN_FONT_PATH to create searchable PDF."

    if source_path.suffix.lower() == ".pdf":
        doc = fitz.open(source_path)
    else:
        image_doc = fitz.open()
        pix = fitz.Pixmap(str(source_path))
        page = image_doc.new_page(width=pix.width, height=pix.height)
        page.insert_image(page.rect, pixmap=pix)
        doc = image_doc

    for page_idx, cells in pages.items():
        if page_idx >= len(doc):
            continue
        page = doc[page_idx]
        if not cells:
            continue
        sx = page.rect.width / max(cells[0].page_width, 1)
        sy = page.rect.height / max(cells[0].page_height, 1)
        font_name = f"KOR{page_idx}"
        page.insert_font(fontname=font_name, fontfile=font_path)
        for cell in cells:
            text = str(cell.final_text or "").strip()
            if not text or text in {"__EMPTY__", "__LLM__"}:
                continue
            rect = fitz.Rect(
                cell.bbox.x1 * sx,
                cell.bbox.y1 * sy,
                cell.bbox.x2 * sx,
                cell.bbox.y2 * sy,
            )
            fontsize = max(4.0, min(10.0, rect.height * 0.42))
            page.insert_textbox(
                rect,
                text,
                fontname=font_name,
                fontsize=fontsize,
                render_mode=3,
                overlay=True,
            )
    doc.save(output_path, garbage=4, deflate=True)
    doc.close()
    return output_path, "created"
