#!/usr/bin/env python3
from pathlib import Path
import sys
from dotenv import load_dotenv

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from mining_ai.config import load_config

load_dotenv(PROJECT / ".env")
cfg = load_config(PROJECT / "config/default.yaml")
print(f"project_root   : {cfg.paths.root}")
print(f"input_document : {cfg.paths.input_document}")
print(f"input exists   : {cfg.paths.input_document.exists()}")
print(f"scan_dir       : {cfg.paths.scan_dir}")
print(f"complete_dir   : {cfg.paths.complete_dir}")
print(f"workspace_dir  : {cfg.paths.workspace_dir}")
