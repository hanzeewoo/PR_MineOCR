from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from rapidfuzz import fuzz, process

from .schema import Candidate, CellRecord
from .utils import compact_text, normalize_text, normalized_edit_distance


@dataclass(frozen=True)
class MiningTerm:
    term: str
    display_term: str
    aliases: tuple[str, ...]
    description: str


def _strip_leading_label(description: str) -> str:
    return re.sub(r"^\s*설명\s*", "", description or "").strip()


def _extract_aliases(term: str) -> tuple[str, tuple[str, ...]]:
    term = normalize_text(term)
    match = re.match(r"^(.*?)\((.*)\)\s*$", term)
    if not match:
        return term, ()
    main = match.group(1).strip()
    inside = match.group(2)
    aliases = tuple(a.strip() for a in re.split(r"[,;/]", inside) if a.strip())
    return main or term, aliases


class MiningTermIndex:
    def __init__(self, terms: list[MiningTerm]) -> None:
        self.terms = terms
        self._choices: dict[str, int] = {}
        for idx, item in enumerate(terms):
            values = [item.term, item.display_term, *item.aliases]
            for value in values:
                key = compact_text(value)
                if len(key) >= 2 and key not in self._choices:
                    self._choices[key] = idx
        self._keys = list(self._choices.keys())

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "MiningTermIndex":
        terms: list[MiningTerm] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"용어사전 JSONL 오류 {path}:{line_no}: {e}") from e
                raw = str(obj.get("term", "")).strip()
                if not raw:
                    continue
                main, aliases = _extract_aliases(raw)
                terms.append(
                    MiningTerm(
                        term=main,
                        display_term=raw,
                        aliases=aliases,
                        description=_strip_leading_label(str(obj.get("description", ""))),
                    )
                )
        return cls(terms)

    def search(self, query: str, limit: int = 5, score_cutoff: float = 48.0) -> list[tuple[MiningTerm, float]]:
        return self.search_safe(query, limit=limit, score_cutoff=score_cutoff)

    def search_safe(self, query: str, limit: int = 5, score_cutoff: float = 48.0) -> list[tuple[MiningTerm, float]]:
        key = compact_text(query)
        if len(key) < 2:
            return []
        hits = process.extract(
            key,
            self._keys,
            scorer=fuzz.WRatio,
            limit=max(limit * 3, limit),
            score_cutoff=score_cutoff,
        )
        seen: set[int] = set()
        out: list[tuple[MiningTerm, float]] = []
        for _matched, score, position in hits:
            term_idx = self._choices[self._keys[int(position)]]
            if term_idx in seen:
                continue
            seen.add(term_idx)
            out.append((self.terms[term_idx], float(score) / 100.0))
            if len(out) >= limit:
                break
        return out



OCR_CONFUSIONS: tuple[tuple[str, str], ...] = (
    ("다이어", "타이어"),
    ("부레이크", "브레이크"),
    ("브레이그", "브레이크"),
    ("누유", "누유"),
    ("유압유", "유압유"),
    ("펑선", "펑크"),
    ("평크", "펑크"),
    ("밀짚", "밀림"),
    ("밧데리", "배터리"),
    ("베터리", "배터리"),
)


def confusion_variants(text: str) -> list[str]:
    variants: set[str] = set()
    for wrong, right in OCR_CONFUSIONS:
        if wrong in text:
            variants.add(text.replace(wrong, right))
        if right in text:
            variants.add(text.replace(right, wrong))
    # Conservative spacing normalization.
    variants.add(re.sub(r"(?<=[가-힣])\s+(?=[가-힣])", "", text))
    return [normalize_text(v) for v in variants if normalize_text(v) and normalize_text(v) != normalize_text(text)]


def infer_role(cell: CellRecord, total_cols: int | None = None) -> str:
    outside = cell.metadata.get("outside_region")
    if outside == "footer":
        return "footer_note"
    if outside == "header":
        text = normalize_text(cell.raw_text)
        if "일일" in text and "점검" in text:
            return "title"
        if re.search(r"\d{4}.*(?:년|월|일)|(?:년|월|일).*\d", text):
            return "date"
        return "approver"
    if cell.row == 0:
        return "title"
    cols = total_cols or int(cell.metadata.get("total_cols", 0) or 0)
    # The supplied daily equipment form has six atomic columns.
    if cols >= 6:
        mapping = {
            0: "equipment_group",
            1: "model",
            2: "registration",
            3: "inspection_note",
            4: "status_yes",
            5: "status_no",
        }
        return mapping.get(cell.col, "unknown")
    return "unknown"


def build_candidates(
    cell: CellRecord,
    term_index: MiningTermIndex,
    max_candidates: int = 8,
    dictionary_top_k: int = 4,
    max_normalized_distance: float = 0.46,
    neighbor_values: Iterable[str] = (),
    llm_name: str = "__LLM__",
) -> list[Candidate]:
    raw = normalize_text(cell.raw_text)
    result: list[Candidate] = []
    seen: set[str] = set()

    def add(text: str, source: str, prior: float = 0.0, term: MiningTerm | None = None) -> None:
        text = normalize_text(text)
        key = compact_text(text)
        if not text or key in seen:
            return
        seen.add(key)
        result.append(
            Candidate(
                text=text,
                source=source,
                prior=float(prior),
                term=term.display_term if term else None,
                description=term.description[:600] if term else None,
            )
        )

    if raw:
        add(raw, "clova", prior=max(0.0, min(1.0, cell.raw_confidence)))
        spaced = re.sub(r"\s+", " ", raw).strip()
        add(spaced, "spacing", prior=0.55)
        for variant in confusion_variants(raw):
            add(variant, "confusion", prior=0.42)

        if cell.role in {"inspection_note", "equipment_group", "model", "unknown"}:
            for term, score in term_index.search_safe(raw, limit=dictionary_top_k):
                distance = normalized_edit_distance(compact_text(raw), compact_text(term.term))
                if distance <= max_normalized_distance:
                    add(term.term, "mining_dictionary", prior=score, term=term)

    if not raw:
        add("__EMPTY__", "empty", prior=1.0)

    if cell.role in {"model", "registration", "equipment_group"}:
        for value in neighbor_values:
            if value and normalized_edit_distance(raw, value) <= 0.35:
                add(value, "layout_repetition", prior=0.70)

    # GNN can explicitly defer to the domain LLM when no discrete candidate is reliable.
    add(llm_name, "defer", prior=0.0)
    if len(result) > max_candidates:
        defer = [c for c in result if c.text == llm_name]
        result = [c for c in result if c.text != llm_name][: max_candidates - 1] + defer[:1]
    return result
