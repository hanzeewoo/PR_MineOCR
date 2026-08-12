#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
from dotenv import load_dotenv

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from mining_ai.clova import ClovaOCRClient, parse_words
from mining_ai.config import load_config
from mining_ai.layout import (
    PageImage,
    assign_words_generic,
    assign_words_to_grid,
    detect_table_grid,
    preprocess_for_ocr,
    render_document,
)
from mining_ai.schema import CellRecord
from mining_ai.terms import MiningTermIndex, build_candidates, infer_role
from mining_ai.utils import read_jsonl, write_jsonl


def merge_existing(cells: list[CellRecord], annotation_path: Path) -> None:
    if not annotation_path.exists():
        return
    existing = {
        (r["document_id"], int(r["page_index"]), int(r["row"]), int(r["col"])): r
        for r in read_jsonl(annotation_path)
    }
    for cell in cells:
        old = existing.get((cell.document_id, cell.page_index, cell.row, cell.col))
        if not old:
            continue
        cell.gt_text = str(old.get("gt_text", ""))
        cell.reviewed = bool(old.get("reviewed", False))
        cell.role = str(old.get("role", cell.role))
        cell.metadata.update(old.get("metadata", {}))


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF/이미지에서 CLOVA OCR 및 셀 annotation 초안을 생성합니다.")
    parser.add_argument("input", nargs="?", default=None, help="PDF 또는 이미지 파일. 생략하면 config paths.input_document 사용")
    parser.add_argument("--config", default=str(PROJECT / "config/default.yaml"))
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--no-ocr", action="store_true", help="OCR 호출 없이 레이아웃/빈 annotation만 생성")
    parser.add_argument("--force-ocr", action="store_true", help="캐시를 무시하고 CLOVA를 다시 호출")
    args = parser.parse_args()

    load_dotenv(PROJECT / ".env")
    cfg = load_config(args.config, args.project_root)
    ocr_cfg = cfg.section("ocr")
    layout_cfg = cfg.section("layout")
    cand_cfg = cfg.section("candidate_generation")
    gnn_cfg = cfg.section("gnn")

    source = Path(args.input).expanduser().resolve() if args.input else cfg.paths.input_document
    if not source.exists():
        raise FileNotFoundError(f"입력 문서가 없습니다: {source}")
    workspace = cfg.paths.workspace_dir
    pages_dir = workspace / "pages"
    normalized_dir = workspace / "normalized"
    crops_dir = workspace / "crops"
    annotations_dir = workspace / "annotations"
    cache_dir = workspace / "cache" / "clova"
    for d in (pages_dir, normalized_dir, crops_dir, annotations_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    pages = render_document(source, pages_dir, dpi=int(ocr_cfg.get("render_dpi", 300)))
    terms = MiningTermIndex.from_jsonl(cfg.paths.terms_path)
    client = None if args.no_ocr else ClovaOCRClient(
        timeout=int(ocr_cfg.get("request_timeout_sec", 90)),
        retries=int(ocr_cfg.get("max_retries", 3)),
        cache_dir=cache_dir,
        enable_table_detection=bool(ocr_cfg.get("enable_table_detection", True)),
    )

    all_cells: list[CellRecord] = []
    page_summaries: list[dict] = []
    for page in pages:
        image = cv2.imread(str(page.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"이미지를 읽지 못했습니다: {page.image_path}")
        normalized = preprocess_for_ocr(image)
        normalized_path = normalized_dir / page.image_path.name
        cv2.imwrite(str(normalized_path), normalized)
        normalized_page = PageImage(
            source_file=page.source_file,
            document_id=page.document_id,
            page_index=page.page_index,
            image_path=normalized_path,
            width=normalized.shape[1],
            height=normalized.shape[0],
        )

        words = []
        if client:
            response = client.recognize(normalized_path, use_cache=not args.force_ocr)
            words = parse_words(response)

        grid = detect_table_grid(
            normalized,
            min_horizontal_line_ratio=float(layout_cfg.get("min_horizontal_line_ratio", 0.32)),
            min_vertical_line_ratio=float(layout_cfg.get("min_vertical_line_ratio", 0.28)),
            line_cluster_gap_px=int(layout_cfg.get("line_cluster_gap_px", 6)),
        )
        page_crop_dir = crops_dir / page.document_id
        if grid:
            cells = assign_words_to_grid(
                normalized_page,
                words,
                grid,
                page_crop_dir,
                inner_margin=int(layout_cfg.get("cell_inner_margin_px", 5)),
            )
            total_cols = grid.cols
        else:
            cells = assign_words_generic(normalized_page, words, page_crop_dir)
            total_cols = max((c.col for c in cells), default=-1) + 1

        column_values: dict[int, list[str]] = defaultdict(list)
        for cell in cells:
            cell.metadata["total_cols"] = total_cols
            cell.role = infer_role(cell, total_cols)
            if cell.raw_text and not cell.metadata.get("outside_region"):
                column_values[cell.col].append(cell.raw_text)
        for cell in cells:
            neighbors = [v for v in column_values[cell.col] if v != cell.raw_text]
            cell.candidates = build_candidates(
                cell,
                terms,
                max_candidates=int(cand_cfg.get("max_candidates", 8)),
                dictionary_top_k=int(cand_cfg.get("dictionary_top_k", 4)),
                max_normalized_distance=float(cand_cfg.get("dictionary_max_normalized_distance", 0.46)),
                neighbor_values=neighbors,
                llm_name=str(gnn_cfg.get("llm_candidate_name", "__LLM__")),
            )
        all_cells.extend(cells)
        page_summaries.append(
            {
                "page": page.page_index + 1,
                "words": len(words),
                "cells": len(cells),
                "grid": None if not grid else {
                    "rows": grid.rows,
                    "cols": grid.cols,
                    "confidence": grid.confidence,
                    "x_lines": grid.x_lines,
                    "y_lines": grid.y_lines,
                },
            }
        )
        print(f"page {page.page_index + 1}/{len(pages)}: words={len(words)}, cells={len(cells)}, grid={'yes' if grid else 'no'}")

    annotation_path = annotations_dir / f"{pages[0].document_id}.jsonl"
    merge_existing(all_cells, annotation_path)
    write_jsonl(annotation_path, (cell.to_dict() for cell in all_cells))
    manifest_path = annotations_dir / f"{pages[0].document_id}.manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source": str(source),
                "document_id": pages[0].document_id,
                "pages": len(pages),
                "annotation_path": str(annotation_path),
                "terms_path": str(cfg.paths.terms_path),
                "page_summaries": page_summaries,
                "note": "GNN/LLM supervised training requires reviewed gt_text labels. Run scripts/annotation_app.py.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nannotation: {annotation_path}")
    print(f"manifest:   {manifest_path}")
    print("다음: streamlit run scripts/annotation_app.py -- --annotations <annotation.jsonl>")


if __name__ == "__main__":
    main()
