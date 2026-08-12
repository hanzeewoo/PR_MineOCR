#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from mining_ai.config import load_config
from mining_ai.llm import SYSTEM_PROMPT, build_user_payload, extract_protected_tokens
from mining_ai.schema import BBox, Candidate, CellRecord
from mining_ai.terms import MiningTermIndex
from mining_ai.utils import compact_text, normalize_text, read_jsonl, seed_everything, write_jsonl

CHAR_CONFUSIONS = {
    "타": ["다", "하"], "이": ["ㅣ", "l"], "어": ["여"], "펑": ["평"],
    "크": ["그"], "브": ["부"], "레": ["네"], "배": ["베"], "터": ["더"],
    "누": ["뉴"], "유": ["우"], "압": ["앞"], "밀": ["밀"], "림": ["림"],
}


def corrupt_term(text: str, rng: random.Random) -> str:
    text = normalize_text(text)
    chars = list(text)
    positions = [i for i, ch in enumerate(chars) if ch in CHAR_CONFUSIONS]
    if positions:
        pos = rng.choice(positions)
        chars[pos] = rng.choice(CHAR_CONFUSIONS[chars[pos]])
    corrupted = "".join(chars)
    if len(corrupted) >= 4 and rng.random() < 0.65:
        pos = rng.randint(1, len(corrupted) - 1)
        corrupted = corrupted[:pos] + " " + corrupted[pos:]
    return corrupted if corrupted != text else text.replace(" ", "", 1) if " " in text else text[:1] + " " + text[1:]


def contexts(page_cells: list[CellRecord], target: CellRecord) -> tuple[list[str], list[str]]:
    row = [c.raw_text for c in sorted(page_cells, key=lambda c: c.col) if c.row == target.row and c is not target]
    col = [c.raw_text for c in sorted(page_cells, key=lambda c: c.row) if c.col == target.col and c is not target]
    return row[:8], col[:8]


def make_example(
    cell: CellRecord,
    page_cells: list[CellRecord],
    terms: MiningTermIndex,
    regexes: list[str],
    source: str,
) -> dict:
    row_ctx, col_ctx = contexts(page_cells, cell)
    hits = terms.search_safe(cell.raw_text or cell.gt_text, limit=5)
    retrieved = [{"term": term.display_term, "description": term.description[:260]} for term, _ in hits]
    candidates = [c.text for c in cell.candidates]
    protected = extract_protected_tokens(cell.raw_text, regexes)
    payload = build_user_payload(
        cell.raw_text,
        cell.role,
        row_ctx,
        col_ctx,
        candidates,
        retrieved,
        protected,
    )
    target = normalize_text(cell.gt_text)
    action = "keep" if normalize_text(cell.raw_text) == target else "correct"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": payload},
            {"role": "assistant", "content": json.dumps({"text": target, "action": action}, ensure_ascii=False)},
        ],
        "metadata": {
            "source": source,
            "document_id": cell.document_id,
            "page_index": cell.page_index,
            "row": cell.row,
            "col": cell.col,
            "role": cell.role,
            "is_real": source == "real",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="검수 셀과 광산 용어사전으로 EXAONE SFT 데이터셋을 만듭니다.")
    parser.add_argument("annotations", nargs="+", help="검수된 annotation JSONL")
    parser.add_argument("--config", default=str(PROJECT / "config/default.yaml"))
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, args.project_root)
    seed = int(cfg.section("training").get("seed", 42))
    seed_everything(seed)
    rng = random.Random(seed)
    out_dir = Path(args.output_dir) if args.output_dir else cfg.paths.workspace_dir / "llm_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    terms = MiningTermIndex.from_jsonl(cfg.paths.terms_path)
    regexes = list(cfg.section("llm").get("protected_identifier_regexes", []))

    all_cells: list[CellRecord] = []
    for path in args.annotations:
        all_cells.extend(CellRecord.from_dict(row) for row in read_jsonl(path))
    reviewed_cells = [c for c in all_cells if c.reviewed]
    if not reviewed_cells:
        raise SystemExit("검수 완료 셀이 없습니다.")
    by_page: dict[tuple[str, int], list[CellRecord]] = defaultdict(list)
    for cell in all_cells:
        by_page[(cell.document_id, cell.page_index)].append(cell)
    reviewed_by_page: dict[tuple[str, int], list[CellRecord]] = defaultdict(list)
    for cell in reviewed_cells:
        reviewed_by_page[(cell.document_id, cell.page_index)].append(cell)

    page_keys = sorted(reviewed_by_page)
    rng.shuffle(page_keys)
    n = len(page_keys)
    train_end = max(1, int(n * 0.8))
    valid_end = max(train_end + 1, int(n * 0.9)) if n >= 3 else n
    split_keys = {
        "train": set(page_keys[:train_end]),
        "valid": set(page_keys[train_end:valid_end]),
        "test": set(page_keys[valid_end:]),
    }
    if not split_keys["valid"] and len(page_keys) > 1:
        split_keys["valid"].add(page_keys[-1])
        split_keys["train"].discard(page_keys[-1])

    datasets: dict[str, list[dict]] = {"train": [], "valid": [], "test": []}
    for split, keys in split_keys.items():
        for key in keys:
            page_cells = by_page[key]
            for cell in reviewed_by_page[key]:
                datasets[split].append(make_example(cell, page_cells, terms, regexes, "real"))

    # Synthetic term corruptions augment only the training split. Definitions are retrieval context,
    # not the desired output, so the model is trained to emit the canonical term only.
    synth_per_term = int(cfg.section("training").get("synthetic_pairs_per_term", 2))
    for term in terms.terms:
        clean = normalize_text(term.term)
        if len(clean) < 2 or len(clean) > 40:
            continue
        for _ in range(synth_per_term):
            noisy = corrupt_term(clean, rng)
            fake = CellRecord(
                document_id="synthetic_terms",
                source_file=str(cfg.paths.terms_path),
                page_index=0,
                page_width=1,
                page_height=1,
                row=0,
                col=0,
                bbox=BBox(0, 0, 1, 1),
            )
            fake.raw_text = noisy
            fake.gt_text = clean
            fake.reviewed = True
            fake.role = "inspection_note"
            fake.candidates = [Candidate(noisy, "clova", 0.5), Candidate(clean, "mining_dictionary", 0.9, term.display_term, term.description[:600])]
            datasets["train"].append(make_example(fake, [fake], terms, regexes, "synthetic_term"))

    for split, rows in datasets.items():
        rng.shuffle(rows)
        write_jsonl(out_dir / f"{split}.jsonl", rows)
        real_count = sum(r["metadata"]["is_real"] for r in rows)
        print(f"{split}: total={len(rows)}, real={real_count}")
    real_train = sum(r["metadata"]["is_real"] for r in datasets["train"])
    warning_limit = int(cfg.section("training").get("min_real_llm_pairs_warning", 500))
    if real_train < warning_limit:
        print(f"경고: 실제 교정 학습쌍이 {real_train}개입니다. 안정적인 도메인 교정을 위해 최소 {warning_limit}개 이상을 권장합니다.")
    manifest = {
        "version": 3,
        "seed": seed,
        "terms": len(terms.terms),
        "counts": {k: len(v) for k, v in datasets.items()},
        "real_counts": {k: sum(r["metadata"]["is_real"] for r in v) for k, v in datasets.items()},
        "note": "valid/test are real reviewed cells only; synthetic data is train-only.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"output: {out_dir}")


if __name__ == "__main__":
    main()
