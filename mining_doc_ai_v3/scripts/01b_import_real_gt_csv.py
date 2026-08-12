#!/usr/bin/env python3
"""2024년 7월 일일장비점검 GT CSV를 bootstrap annotation JSONL에 자동 결합합니다.

기본 매핑
- PDF 페이지: 2024-07-01부터 2024-07-31까지 일요일을 제외한 순서
- annotation 표 row 0: CSV의 '장비/형식/등록번호/점검내용' 헤더(row index 1)
- annotation 표 row 1..27: CSV의 장비 데이터(row index 2..28)
- annotation col 0..3만 GT로 입력
- col 4..5(이상 유/무 체크)는 CSV에 신뢰할 만한 값이 없으므로 미검수 유지
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from datetime import date
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL 파싱 실패 {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_csv_flexible(path: Path) -> list[list[str]]:
    last_error: Exception | None = None
    for encoding in ("cp949", "utf-8-sig", "utf-8"):
        try:
            with path.open("r", encoding=encoding, newline="") as f:
                reader = csv.reader(f)
                data = [[cell.strip() for cell in row] for row in reader]
            # pandas로 저장된 CSV의 첫 줄은 컬럼명이고, 다음 줄부터 실제 행이다.
            return data
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"CSV 인코딩을 읽지 못했습니다: {path}: {last_error}")


def parse_day_from_csv(rows: list[list[str]], filename: str) -> int | None:
    # 첫 데이터 행 또는 파일명에서 날짜 추출
    joined = " ".join(" ".join(row) for row in rows[:4])
    m = re.search(r"2024\s*년\s*7\s*월\s*(\d{1,2})\s*일", joined)
    if m:
        return int(m.group(1))
    m = re.search(r"2407(\d{2})", filename)
    return int(m.group(1)) if m else None


def expected_page_days() -> list[int]:
    # 제공된 27페이지 PDF는 2024년 7월의 일요일(7,14,21,28)을 제외한 날짜 순서다.
    return [d for d in range(1, 32) if date(2024, 7, d).weekday() != 6]


def clean_gt(value: str, question_mark_mode: str) -> str:
    value = value.strip()
    if question_mark_mode == "space":
        value = re.sub(r"\s*\?\s*", " ", value)
        value = re.sub(r"\s+", " ", value).strip()
    elif question_mark_mode == "newline":
        value = re.sub(r"\s*\?\s*", "\n", value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="실제 GT CSV를 annotation JSONL에 결합합니다.")
    parser.add_argument("annotations", help="workspace/annotations/<문서>.jsonl")
    parser.add_argument("gt_dir", help="240701.csv 등이 들어 있는 폴더")
    parser.add_argument(
        "--question-mark-mode",
        choices=("keep", "space", "newline"),
        default="keep",
        help="GT의 ? 처리 방식. 기본 keep(그대로 유지)",
    )
    parser.add_argument("--dry-run", action="store_true", help="파일을 수정하지 않고 매핑 결과만 출력")
    args = parser.parse_args()

    annotation_path = Path(args.annotations).expanduser().resolve()
    gt_dir = Path(args.gt_dir).expanduser().resolve()
    if not annotation_path.exists():
        raise FileNotFoundError(annotation_path)
    if not gt_dir.is_dir():
        raise NotADirectoryError(gt_dir)

    records = read_jsonl(annotation_path)
    page_indices = sorted({int(r["page_index"]) for r in records})
    page_days = expected_page_days()
    page_to_day = {page_idx: page_days[i] for i, page_idx in enumerate(page_indices) if i < len(page_days)}

    gt_by_day: dict[int, list[list[str]]] = {}
    duplicates: dict[int, list[str]] = {}
    for csv_path in sorted(gt_dir.glob("*.csv")):
        if "복사본" in csv_path.name:
            continue
        rows = read_csv_flexible(csv_path)
        day = parse_day_from_csv(rows, csv_path.name)
        if day is None:
            print(f"경고: 날짜를 찾지 못해 제외: {csv_path.name}")
            continue
        if day in gt_by_day:
            duplicates.setdefault(day, []).append(csv_path.name)
            continue
        gt_by_day[day] = rows

    # CSV raw 구조: 1행 컬럼명, 2행 날짜, 3행 표 헤더, 4행부터 장비 데이터.
    # csv.reader index 기준: 0=컬럼명, 1=날짜, 2=표 헤더, 3..29=장비 데이터.
    role_by_col = {0: "equipment_group", 1: "model", 2: "registration", 3: "inspection_note"}
    updated = 0
    pages_updated: set[int] = set()
    question_marks = 0
    unmatched_pages: list[tuple[int, int]] = []

    for record in records:
        page_idx = int(record.get("page_index", -1))
        day = page_to_day.get(page_idx)
        if day is None or day not in gt_by_day:
            continue
        # 주 표 셀만 처리
        metadata = record.get("metadata") or {}
        if not metadata.get("inside_grid", False):
            continue
        row = int(record.get("row", -1))
        col = int(record.get("col", -1))
        if not (0 <= row <= 27 and 0 <= col <= 3):
            continue

        csv_rows = gt_by_day[day]
        csv_row_idx = row + 2  # row0->표 헤더(index2), row1->첫 장비(index3)
        if csv_row_idx >= len(csv_rows):
            continue
        csv_row = csv_rows[csv_row_idx]
        value = csv_row[col] if col < len(csv_row) else ""
        question_marks += value.count("?")
        gt_text = clean_gt(value, args.question_mark_mode)

        record["gt_text"] = gt_text
        record["reviewed"] = True
        record["role"] = role_by_col[col]
        record.setdefault("metadata", {})["label_source"] = "real_csv"
        record["metadata"]["gt_day"] = f"2024-07-{day:02d}"
        record["metadata"]["gt_csv"] = f"2407{day:02d}.csv"
        updated += 1
        pages_updated.add(page_idx)

    for page_idx, day in page_to_day.items():
        if day not in gt_by_day:
            unmatched_pages.append((page_idx + 1, day))

    print(f"annotation records : {len(records):,}")
    print(f"GT CSV days       : {sorted(gt_by_day)}")
    print(f"updated cells     : {updated:,}")
    print(f"updated pages     : {len(pages_updated)} / {len(page_indices)}")
    print(f"question marks    : {question_marks:,} (mode={args.question_mark_mode})")
    if duplicates:
        print(f"duplicate days    : {duplicates}")
    if unmatched_pages:
        print("GT가 없는 PDF 페이지(페이지:7월 날짜):")
        print("  " + ", ".join(f"p{p}:{d:02d}" for p, d in unmatched_pages))

    if updated == 0:
        raise SystemExit("매핑된 GT 셀이 없습니다. CSV 위치와 annotation 구조를 확인하십시오.")

    if args.dry_run:
        print("dry-run: annotation 파일을 변경하지 않았습니다.")
        return

    backup = annotation_path.with_suffix(annotation_path.suffix + ".before_gt_import.bak")
    if not backup.exists():
        shutil.copy2(annotation_path, backup)
    write_jsonl(annotation_path, records)
    print(f"저장 완료: {annotation_path}")
    print(f"원본 백업: {backup}")
    print("다음: Streamlit에서 일부 셀과 '?' 포함 GT를 표본 검수한 뒤 graph dataset을 생성하십시오.")


if __name__ == "__main__":
    main()
