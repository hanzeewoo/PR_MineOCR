#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from mining_ai.config import load_config
from mining_ai.pipeline import MiningOCRPipeline
from mining_ai.utils import sha256_file

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def wait_stable(path: Path, seconds: int = 3, checks: int = 3) -> bool:
    previous = -1
    stable = 0
    for _ in range(max(checks * seconds, 1)):
        if not path.exists():
            return False
        size = path.stat().st_size
        if size == previous and size > 0:
            stable += 1
            if stable >= checks:
                return True
        else:
            stable = 0
        previous = size
        time.sleep(seconds)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="ScanDoc 폴더를 감시하고 새 스캔을 자동 처리합니다.")
    parser.add_argument("--config", default=str(PROJECT / "config/default.yaml"))
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--poll-sec", type=int, default=5)
    args = parser.parse_args()
    load_dotenv(PROJECT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_config(args.config, args.project_root)
    state_path = cfg.paths.workspace_dir / "watch_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"processed": {}}
    pipeline = MiningOCRPipeline(cfg)
    logging.info("watching %s", cfg.paths.scan_dir)

    while True:
        for path in sorted(cfg.paths.scan_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED:
                continue
            try:
                digest = sha256_file(path)
            except OSError:
                continue
            if digest in state["processed"]:
                continue
            if not wait_stable(path):
                continue
            try:
                result = pipeline.process(path)
                state["processed"][digest] = {"source": str(path), "run_dir": str(result["run_dir"]), "processed_at": time.time()}
                state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
                logging.info("processed %s -> %s", path.name, result["run_dir"])
            except Exception:
                logging.exception("processing failed: %s", path)
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
