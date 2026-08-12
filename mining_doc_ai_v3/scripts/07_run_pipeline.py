#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from mining_ai.config import load_config
from mining_ai.pipeline import MiningOCRPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="CLOVA -> GNN -> EXAONE 광산 문서 파이프라인")
    parser.add_argument("input", nargs="?", default=None, help="처리할 PDF/이미지. 생략하면 config paths.input_document 사용")
    parser.add_argument("--config", default=str(PROJECT / "config/default.yaml"))
    parser.add_argument("--project-root", default=None)
    args = parser.parse_args()
    load_dotenv(PROJECT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_config(args.config, args.project_root)
    source = Path(args.input).expanduser().resolve() if args.input else cfg.paths.input_document
    if not source.exists():
        raise FileNotFoundError(f"입력 문서가 없습니다: {source}")
    result = MiningOCRPipeline(cfg).process(source)
    print(f"\n완료: {result['run_dir']}")
    for key, value in result["metadata"].items():
        if key in {"excel", "json", "audit", "searchable_pdf", "searchable_pdf_message"}:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
