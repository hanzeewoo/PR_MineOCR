#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path

import torch
from dotenv import load_dotenv

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from mining_ai.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="광산 Document AI 환경/경로를 점검합니다.")
    parser.add_argument("--config", default=str(PROJECT / "config/default.yaml"))
    parser.add_argument("--project-root", default=None)
    args = parser.parse_args()
    load_dotenv(PROJECT / ".env")
    cfg = load_config(args.config, args.project_root)

    print("[paths]")
    for name, value in vars(cfg.paths).items():
        print(f"{name:18s}: {value} {'[OK]' if Path(value).exists() else '[MISSING]'}")
    print("\n[credentials]")
    print("CLOVA_OCR_INVOKE_URL:", "SET" if os.getenv("CLOVA_OCR_INVOKE_URL") else "MISSING")
    print("CLOVA_OCR_SECRET:    ", "SET" if os.getenv("CLOVA_OCR_SECRET") else "MISSING")
    print("HF_TOKEN:            ", "SET" if os.getenv("HF_TOKEN") else "not set (public/local model이면 정상)")

    print("\n[torch/cuda]")
    print("torch:", torch.__version__)
    print("compiled CUDA:", torch.version.cuda)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0))
        print("bf16:", torch.cuda.is_bf16_supported())
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        print("nvidia-smi:", result.stdout.strip() or result.stderr.strip())
    except Exception as e:
        print("nvidia-smi: unavailable", e)

    print("\n[python packages]")
    modules = ["cv2", "fitz", "torch_geometric", "sentence_transformers", "transformers", "peft", "bitsandbytes", "streamlit"]
    for module in modules:
        try:
            imported = importlib.import_module(module)
            version = getattr(imported, "__version__", "unknown")
            print(f"{module:24s}: {version}")
        except Exception as e:
            print(f"{module:24s}: MISSING/ERROR - {e}")

    print("\n[important]")
    if not cfg.paths.gnn_checkpoint.exists():
        print("- GNN 미학습: scripts/01 -> annotation_app -> scripts/02 -> scripts/03")
    if not cfg.paths.llm_adapter_dir.exists() and not cfg.paths.llm_merged_dir.exists():
        print("- EXAONE 미학습: scripts/04 -> scripts/05 (선택 scripts/06)")
    if not torch.cuda.is_available():
        print("- 추론은 CPU로 일부 가능하지만 EXAONE QLoRA 학습은 진행하지 마십시오. CUDA 호환을 먼저 해결하십시오.")


if __name__ == "__main__":
    main()
