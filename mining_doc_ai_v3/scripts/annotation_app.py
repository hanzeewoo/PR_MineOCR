#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import streamlit as st

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from mining_ai.schema import CellRecord
from mining_ai.utils import read_jsonl, write_jsonl

ROLES = [
    "unknown", "title", "date", "approver", "equipment_group", "model",
    "registration", "inspection_note", "status_yes", "status_no", "footer_note",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--annotations", required=True)
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args


@st.cache_data(show_spinner=False)
def load_records(path: str) -> list[dict]:
    return read_jsonl(path)


def save_records(path: Path, records: list[dict]) -> None:
    write_jsonl(path, records)
    load_records.clear()


def main() -> None:
    args = parse_args()
    path = Path(args.annotations).expanduser().resolve()
    st.set_page_config(page_title="광산 OCR 셀 정답 라벨링", layout="wide")
    st.title("광산 OCR 셀 정답 라벨링")
    st.caption("raw_text가 정확하면 그대로 승인하고, 틀린 경우 gt_text만 수정하십시오. 차량번호·모델명·수량은 특히 주의하십시오.")

    records = load_records(str(path))
    if not records:
        st.error("annotation 데이터가 비어 있습니다.")
        return
    for record in records:
        record.setdefault("reviewed", False)
        record.setdefault("gt_text", "")
        record.setdefault("role", "unknown")

    unreviewed_only = st.sidebar.checkbox("미검수 셀만", value=True)
    nonempty_only = st.sidebar.checkbox("OCR 텍스트가 있는 셀만", value=True)
    filtered = [
        idx for idx, r in enumerate(records)
        if (not unreviewed_only or not r.get("reviewed"))
        and (not nonempty_only or bool(str(r.get("raw_text", "")).strip()))
    ]
    if not filtered:
        st.success("현재 필터에 해당하는 셀이 없습니다. 검수가 완료되었을 수 있습니다.")
        return

    if "cursor" not in st.session_state:
        st.session_state.cursor = 0
    st.session_state.cursor = min(max(st.session_state.cursor, 0), len(filtered) - 1)
    pos = st.sidebar.number_input(
        "셀 번호",
        min_value=1,
        max_value=len(filtered),
        value=st.session_state.cursor + 1,
        step=1,
    )
    st.session_state.cursor = int(pos) - 1
    record_idx = filtered[st.session_state.cursor]
    record = records[record_idx]

    reviewed_count = sum(bool(r.get("reviewed")) for r in records)
    st.sidebar.progress(reviewed_count / max(len(records), 1))
    st.sidebar.write(f"전체 {len(records):,} / 검수 {reviewed_count:,} / 현재 필터 {len(filtered):,}")

    left, right = st.columns([1.2, 1.0])
    with left:
        st.subheader(f"페이지 {int(record['page_index']) + 1}, 행 {record['row']}, 열 {record['col']}")
        crop_path = Path(record.get("crop_path", ""))
        if crop_path.exists():
            st.image(str(crop_path), caption="셀 크롭", use_container_width=True)
        page_path = Path(record.get("page_image_path", ""))
        with st.expander("전체 페이지 보기"):
            if page_path.exists():
                st.image(str(page_path), use_container_width=True)
        st.json({
            "raw_confidence": record.get("raw_confidence"),
            "bbox": record.get("bbox"),
            "candidates": record.get("candidates", []),
        }, expanded=False)

    with right:
        raw = str(record.get("raw_text", ""))
        st.text_area("CLOVA OCR 원문", value=raw, height=110, disabled=True)
        gt_default = str(record.get("gt_text", "")) or raw
        gt = st.text_area("전문가 정답(gt_text)", value=gt_default, height=150, key=f"gt-{record_idx}")
        role_current = record.get("role", "unknown")
        role = st.selectbox("셀 역할", ROLES, index=ROLES.index(role_current) if role_current in ROLES else 0, key=f"role-{record_idx}")
        notes = st.text_input("검수 메모(선택)", value=str(record.get("metadata", {}).get("review_note", "")), key=f"note-{record_idx}")

        c1, c2, c3 = st.columns(3)
        save = c1.button("저장 후 다음", type="primary", use_container_width=True)
        raw_ok = c2.button("원문이 정답", use_container_width=True)
        empty = c3.button("정답은 빈칸", use_container_width=True)
        prev = st.button("이전", use_container_width=True)

        if raw_ok:
            gt = raw
            save = True
        if empty:
            gt = ""
            save = True
        if save:
            record["gt_text"] = gt.strip()
            record["role"] = role
            record["reviewed"] = True
            record.setdefault("metadata", {})["review_note"] = notes
            records[record_idx] = record
            save_records(path, records)
            st.session_state.cursor = min(st.session_state.cursor + 1, max(len(filtered) - 1, 0))
            st.rerun()
        if prev:
            st.session_state.cursor = max(st.session_state.cursor - 1, 0)
            st.rerun()

    st.warning("정답 라벨은 자동 OCR로 대체할 수 없습니다. 최소한 검증/시험 세트는 전문가가 원문 이미지를 보고 직접 판독해야 합니다.")


if __name__ == "__main__":
    main()
