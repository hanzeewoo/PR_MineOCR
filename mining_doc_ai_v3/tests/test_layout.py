from pathlib import Path

import cv2

from mining_ai.layout import detect_table_grid, preprocess_for_ocr, render_document


def test_sample_daily_equipment_grid(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    pdf = root / "data/raw/24년 7월 일일장비 점검현황.pdf"
    pages = render_document(pdf, tmp_path, dpi=120)
    assert len(pages) == 27
    image = cv2.imread(str(pages[0].image_path), cv2.IMREAD_COLOR)
    grid = detect_table_grid(preprocess_for_ocr(image))
    assert grid is not None
    assert grid.rows == 28
    assert grid.cols == 6
