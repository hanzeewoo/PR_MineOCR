from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _resolve_path(root: Path, value: str | Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (root / p).resolve()


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    input_document: Path
    scan_dir: Path
    complete_dir: Path
    workspace_dir: Path
    terms_path: Path
    gnn_checkpoint: Path
    llm_adapter_dir: Path
    llm_merged_dir: Path


@dataclass
class AppConfig:
    raw: dict[str, Any]
    paths: ProjectPaths

    def section(self, name: str) -> dict[str, Any]:
        section = self.raw.get(name, {})
        if not isinstance(section, dict):
            raise TypeError(f"설정 '{name}'은 객체여야 합니다.")
        return section

    def ensure_directories(self) -> None:
        for path in (
            self.paths.scan_dir,
            self.paths.complete_dir,
            self.paths.workspace_dir,
            self.paths.gnn_checkpoint.parent,
            self.paths.llm_adapter_dir.parent,
            self.paths.llm_merged_dir.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


def load_config(config_path: str | Path, project_root: str | Path | None = None) -> AppConfig:
    config_path = Path(config_path).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"설정 파일이 없습니다: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    env_root = os.getenv("MINING_AI_PROJECT_ROOT")
    requested_root = project_root or raw.get("project_root") or env_root or config_path.parent.parent
    root = Path(requested_root).expanduser()
    if not root.is_absolute():
        root = (config_path.parent.parent / root).resolve()
    else:
        root = root.resolve()

    p = raw.get("paths", {})
    paths = ProjectPaths(
        root=root,
        input_document=_resolve_path(root, p.get("input_document", "data/raw/24년 7월 일일장비 점검현황.pdf")),
        scan_dir=_resolve_path(root, p.get("scan_dir", "data/ScanDoc")),
        complete_dir=_resolve_path(root, p.get("complete_dir", "data/CompleteDoc")),
        workspace_dir=_resolve_path(root, p.get("workspace_dir", "workspace")),
        terms_path=_resolve_path(root, p.get("terms_path", "data/domain/mine_terms_with_desc.jsonl")),
        gnn_checkpoint=_resolve_path(root, p.get("gnn_checkpoint", "models/gnn/layout_candidate_gnn.pt")),
        llm_adapter_dir=_resolve_path(root, p.get("llm_adapter_dir", "models/llm/exaone35-mining-ocr-lora")),
        llm_merged_dir=_resolve_path(root, p.get("llm_merged_dir", "models/llm/exaone35-mining-ocr-merged")),
    )
    cfg = AppConfig(raw=raw, paths=paths)
    cfg.ensure_directories()
    return cfg


def save_resolved_config(cfg: AppConfig, output_path: str | Path) -> None:
    out = dict(cfg.raw)
    out["project_root"] = str(cfg.paths.root)
    out["paths"] = {
        "input_document": str(cfg.paths.input_document),
        "scan_dir": str(cfg.paths.scan_dir),
        "complete_dir": str(cfg.paths.complete_dir),
        "workspace_dir": str(cfg.paths.workspace_dir),
        "terms_path": str(cfg.paths.terms_path),
        "gnn_checkpoint": str(cfg.paths.gnn_checkpoint),
        "llm_adapter_dir": str(cfg.paths.llm_adapter_dir),
        "llm_merged_dir": str(cfg.paths.llm_merged_dir),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, allow_unicode=True, sort_keys=False)
