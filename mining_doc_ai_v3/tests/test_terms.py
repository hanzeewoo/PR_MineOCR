from pathlib import Path

from mining_ai.terms import MiningTermIndex


def test_terms_load() -> None:
    root = Path(__file__).resolve().parents[1]
    index = MiningTermIndex.from_jsonl(root / "data/domain/mine_terms_with_desc.jsonl")
    assert len(index.terms) == 751
    assert all(term.term for term in index.terms)
