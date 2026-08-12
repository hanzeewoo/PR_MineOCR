#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from mining_ai.config import load_config
from mining_ai.graph import RoleVocabulary, TextEmbeddingEncoder, build_page_graph, save_graphs
from mining_ai.schema import CellRecord
from mining_ai.terms import MiningTermIndex, build_candidates, infer_role
from mining_ai.utils import read_jsonl, seed_everything


def split_groups(keys: list[str], seed: int, ratios: tuple[float, float, float]) -> dict[str, list[str]]:
    rng = random.Random(seed)
    keys = list(keys)
    rng.shuffle(keys)
    n = len(keys)
    n_train = max(1, int(round(n * ratios[0]))) if n else 0
    n_valid = int(round(n * ratios[1]))
    if n >= 3:
        n_valid = max(1, n_valid)
    n_train = min(n_train, max(1, n - n_valid - (1 if n >= 3 else 0)))
    train = keys[:n_train]
    valid = keys[n_train:n_train + n_valid]
    test = keys[n_train + n_valid:]
    if n >= 2 and not valid:
        valid = [train.pop()]
    if n >= 3 and not test:
        test = [train.pop()]
    return {"train": train, "valid": valid, "test": test}


def main() -> None:
    parser = argparse.ArgumentParser(description="검수된 셀 JSONL을 PyG 그래프 데이터셋으로 변환합니다.")
    parser.add_argument("annotations", nargs="+", help="workspace/annotations/*.jsonl")
    parser.add_argument("--config", default=str(PROJECT / "config/default.yaml"))
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, args.project_root)
    seed = int(cfg.section("training").get("seed", 42))
    seed_everything(seed)
    roles = RoleVocabulary(list(cfg.section("roles").get("labels", ["unknown"])))
    text_cfg = cfg.section("text_encoder")
    cand_cfg = cfg.section("candidate_generation")
    gnn_cfg = cfg.section("gnn")
    output_dir = Path(args.output_dir) if args.output_dir else cfg.paths.workspace_dir / "graphs"
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[CellRecord] = []
    for annotation in args.annotations:
        records.extend(CellRecord.from_dict(row) for row in read_jsonl(annotation))
    if not records:
        raise SystemExit("annotation 레코드가 없습니다.")
    reviewed = sum(cell.reviewed for cell in records)
    if reviewed == 0:
        raise SystemExit("reviewed=true인 셀이 없습니다. annotation_app.py로 정답을 먼저 검수하십시오.")

    terms = MiningTermIndex.from_jsonl(cfg.paths.terms_path)
    grouped: dict[tuple[str, int], list[CellRecord]] = defaultdict(list)
    for cell in records:
        grouped[(cell.document_id, cell.page_index)].append(cell)
    for cells in grouped.values():
        total_cols = max((c.col for c in cells), default=-1) + 1
        column_values: dict[int, list[str]] = defaultdict(list)
        for cell in cells:
            if cell.role == "unknown":
                cell.role = infer_role(cell, total_cols)
            if cell.raw_text:
                column_values[cell.col].append(cell.raw_text)
        for cell in cells:
            if not cell.candidates:
                cell.candidates = build_candidates(
                    cell,
                    terms,
                    max_candidates=int(cand_cfg.get("max_candidates", 8)),
                    dictionary_top_k=int(cand_cfg.get("dictionary_top_k", 4)),
                    max_normalized_distance=float(cand_cfg.get("dictionary_max_normalized_distance", 0.46)),
                    neighbor_values=[v for v in column_values[cell.col] if v != cell.raw_text],
                    llm_name=str(gnn_cfg.get("llm_candidate_name", "__LLM__")),
                )

    encoder = TextEmbeddingEncoder(
        str(text_cfg.get("model_name_or_path")),
        device=args.device,
        batch_size=int(text_cfg.get("batch_size", 64)),
        normalize=bool(text_cfg.get("normalize_embeddings", True)),
    )
    graphs = []
    for key, cells in sorted(grouped.items()):
        cells.sort(key=lambda c: (c.row, c.col))
        graphs.append(
            build_page_graph(
                cells,
                encoder,
                roles,
                max_candidates=int(cand_cfg.get("max_candidates", 8)),
                llm_name=str(gnn_cfg.get("llm_candidate_name", "__LLM__")),
                include_targets=True,
            )
        )
        print(f"graph {key}: cells={len(cells)}, reviewed={sum(c.reviewed for c in cells)}")
    graph_paths = save_graphs(graphs, output_dir)

    document_ids = sorted({g.document_id for g in graphs})
    split_by = "document" if len(document_ids) >= 3 else "page"
    if split_by == "document":
        split_keys = document_ids
        key_for_graph = lambda g: g.document_id
    else:
        split_keys = [f"{g.document_id}::p{int(g.page_index):03d}" for g in graphs]
        key_for_graph = lambda g: f"{g.document_id}::p{int(g.page_index):03d}"
    train_cfg = cfg.section("training")
    ratios = (
        float(train_cfg.get("train_ratio", 0.8)),
        float(train_cfg.get("valid_ratio", 0.1)),
        float(train_cfg.get("test_ratio", 0.1)),
    )
    split = split_groups(split_keys, seed, ratios)
    path_by_graph_key = {key_for_graph(g): str(p) for g, p in zip(graphs, graph_paths)}
    if split_by == "document":
        split_paths = {
            name: [str(p) for g, p in zip(graphs, graph_paths) if g.document_id in keys]
            for name, keys in split.items()
        }
    else:
        split_paths = {name: [path_by_graph_key[k] for k in keys] for name, keys in split.items()}

    manifest = {
        "version": 3,
        "split_by": split_by,
        "seed": seed,
        "reviewed_cells": reviewed,
        "total_cells": len(records),
        "text_encoder": str(text_cfg.get("model_name_or_path")),
        "embedding_dim": encoder.embedding_dim,
        "node_dim": int(graphs[0].x.shape[-1]),
        "candidate_dim": int(graphs[0].candidate_x.shape[-1]),
        "edge_dim": int(graphs[0].edge_attr.shape[-1]),
        "roles": roles.labels,
        "max_candidates": int(cand_cfg.get("max_candidates", 8)),
        "splits": split_paths,
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nmanifest: {manifest_path}")
    for name, paths in split_paths.items():
        print(f"{name}: {len(paths)} graphs")
    if len(document_ids) < 3:
        print("경고: 문서가 3개 미만이라 페이지 단위 분할을 사용했습니다. 최종 성능 평가는 날짜/문서 단위 독립 세트로 다시 수행하십시오.")


if __name__ == "__main__":
    main()
