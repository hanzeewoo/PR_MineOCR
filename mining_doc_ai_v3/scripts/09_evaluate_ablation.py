#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from jiwer import wer

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from mining_ai.utils import compact_text, normalize_text, read_jsonl


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def numeric_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]*\d+[A-Za-z0-9가-힣-]*|\d+", normalize_text(text))


def metrics(rows: list[dict], field: str) -> dict[str, float]:
    chars_err = chars_ref = 0
    exact = numeric_exact = 0
    wers = []
    for row in rows:
        gt = normalize_text(row["gt_text"])
        pred = normalize_text(row[field])
        chars_err += edit_distance(gt, pred)
        chars_ref += len(gt)
        exact += compact_text(gt) == compact_text(pred)
        numeric_exact += numeric_tokens(gt) == numeric_tokens(pred)
        try:
            wers.append(wer(gt, pred))
        except ValueError:
            wers.append(float(gt != pred))
    n = max(len(rows), 1)
    return {
        "CER": chars_err / max(chars_ref, 1),
        "WER": float(np.mean(wers)) if wers else math.nan,
        "cell_exact": exact / n,
        "numeric_exact": numeric_exact / n,
        "cells": len(rows),
    }


def bootstrap_delta(rows: list[dict], a: str, b: str, iterations: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    deltas = []
    for _ in range(iterations):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        deltas.append(metrics(sample, b)["CER"] - metrics(sample, a)["CER"])
    return float(np.mean(deltas)), float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description="CLOVA / GNN / GNN+EXAONE 성능을 CER/WER로 비교합니다.")
    parser.add_argument("annotations", help="전문가 gt_text annotation JSONL")
    parser.add_argument("result_json", help="07_run_pipeline.py의 *_final.json")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    gt_rows = read_jsonl(args.annotations)
    gt = {
        (str(r["document_id"]), int(r["page_index"]), int(r["row"]), int(r["col"])): r
        for r in gt_rows if r.get("reviewed")
    }
    result = json.loads(Path(args.result_json).read_text(encoding="utf-8"))
    rows = []
    for page_key, cells in result["pages"].items():
        for cell in cells:
            key = (str(cell["document_id"]), int(cell["page_index"]), int(cell["row"]), int(cell["col"]))
            if key not in gt:
                continue
            rows.append(
                {
                    "gt_text": gt[key].get("gt_text", ""),
                    "clova": cell.get("raw_text", ""),
                    "gnn": cell.get("selected_text", ""),
                    "final": cell.get("final_text", ""),
                    "page": int(cell["page_index"]) + 1,
                    "role": cell.get("role", "unknown"),
                }
            )
    if not rows:
        raise SystemExit("annotation과 결과의 셀 키가 일치하지 않습니다.")
    report = {stage: metrics(rows, stage) for stage in ("clova", "gnn", "final")}
    mean, low, high = bootstrap_delta(rows, "clova", "final")
    report["paired_CER_delta_final_minus_clova"] = {"mean": mean, "95%_CI": [low, high]}
    output = Path(args.output) if args.output else Path(args.result_json).with_name("ablation_metrics.json")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(output.with_suffix(".cells.csv"), index=False, encoding="utf-8-sig")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"saved: {output}")
    if high >= 0:
        print("주의: CER 차이의 95% bootstrap 구간이 0을 포함합니다. CLOVA 대비 개선을 통계적으로 단정하기 어렵습니다.")


if __name__ == "__main__":
    main()
