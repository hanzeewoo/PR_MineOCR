from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from torch_geometric.data import Data

from .schema import Candidate, CellRecord
from .utils import char_type_ratios, compact_text, normalize_text, normalized_edit_distance


SOURCE_ORDER = [
    "clova",
    "spacing",
    "confusion",
    "mining_dictionary",
    "layout_repetition",
    "defer",
    "empty",
]


@dataclass
class RoleVocabulary:
    labels: list[str]

    @property
    def to_id(self) -> dict[str, int]:
        return {label: idx for idx, label in enumerate(self.labels)}


class TextEmbeddingEncoder:
    def __init__(
        self,
        model_name_or_path: str,
        device: str | None = None,
        batch_size: int = 64,
        normalize: bool = True,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.normalize = normalize
        self.model = SentenceTransformer(model_name_or_path, device=self.device)
        self.embedding_dim = int(self.model.get_sentence_embedding_dimension())
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        output: list[np.ndarray | None] = [None] * len(texts)
        missing_texts: list[str] = []
        missing_positions: list[int] = []
        for idx, text in enumerate(texts):
            key = normalize_text(text)
            if key in {"__LLM__", "__EMPTY__", ""}:
                output[idx] = np.zeros(self.embedding_dim, dtype=np.float32)
            elif key in self._cache:
                output[idx] = self._cache[key]
            else:
                missing_texts.append(key)
                missing_positions.append(idx)
        if missing_texts:
            vectors = self.model.encode(
                missing_texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
            ).astype(np.float32)
            for pos, text, vector in zip(missing_positions, missing_texts, vectors):
                self._cache[text] = vector
                output[pos] = vector
        return np.stack([x for x in output if x is not None], axis=0)


def _node_extra(cell: CellRecord) -> list[float]:
    bbox = cell.bbox
    width, height = max(cell.page_width, 1), max(cell.page_height, 1)
    text = normalize_text(cell.raw_text)
    return [
        bbox.x1 / width,
        bbox.y1 / height,
        bbox.x2 / width,
        bbox.y2 / height,
        bbox.width / width,
        bbox.height / height,
        bbox.cx / width,
        bbox.cy / height,
        max(0.0, min(1.0, float(cell.raw_confidence))),
        min(len(text), 100) / 100.0,
        *char_type_ratios(text),
        1.0 if not text else 0.0,
    ]


def _candidate_extra(candidate: Candidate, raw: str) -> list[float]:
    source_one_hot = [1.0 if candidate.source == source else 0.0 for source in SOURCE_ORDER]
    if candidate.text in {"__LLM__", "__EMPTY__"}:
        similarity = 0.0 if candidate.text == "__LLM__" else 1.0
        length_ratio = 0.0
    else:
        similarity = 1.0 - normalized_edit_distance(raw, candidate.text)
        length_ratio = min(len(candidate.text), 100) / max(min(len(raw), 100), 1)
        length_ratio = min(length_ratio, 3.0) / 3.0
    return [float(candidate.prior), similarity, length_ratio, *source_one_hot]


def _overlap_1d(a1: float, a2: float, b1: float, b2: float) -> float:
    inter = max(0.0, min(a2, b2) - max(a1, b1))
    return inter / max(min(a2 - a1, b2 - b1), 1e-6)


def _edge_attr(source: CellRecord, target: CellRecord, relation: str) -> list[float]:
    relation_order = ["left", "right", "up", "down", "same_row", "same_col"]
    rel = [1.0 if relation == item else 0.0 for item in relation_order]
    dx = (target.bbox.cx - source.bbox.cx) / max(source.page_width, 1)
    dy = (target.bbox.cy - source.bbox.cy) / max(source.page_height, 1)
    dist = min(math.sqrt(dx * dx + dy * dy), 1.5)
    overlap_x = _overlap_1d(source.bbox.x1, source.bbox.x2, target.bbox.x1, target.bbox.x2)
    overlap_y = _overlap_1d(source.bbox.y1, source.bbox.y2, target.bbox.y1, target.bbox.y2)
    confidence_diff = float(target.raw_confidence - source.raw_confidence)
    return [*rel, dx, dy, dist, overlap_x, overlap_y, confidence_diff]


def build_edges(cells: Sequence[CellRecord]) -> tuple[torch.Tensor, torch.Tensor]:
    edges: list[tuple[int, int]] = []
    attrs: list[list[float]] = []
    by_row: dict[int, list[int]] = defaultdict(list)
    by_col: dict[int, list[int]] = defaultdict(list)
    for idx, cell in enumerate(cells):
        by_row[cell.row].append(idx)
        by_col[cell.col].append(idx)

    def add(a: int, b: int, relation: str) -> None:
        edges.append((a, b))
        attrs.append(_edge_attr(cells[a], cells[b], relation))

    for indexes in by_row.values():
        indexes.sort(key=lambda idx: cells[idx].bbox.cx)
        for left, right in zip(indexes, indexes[1:]):
            add(left, right, "right")
            add(right, left, "left")
        # A long row can carry context beyond immediate neighbors.
        for a, b in zip(indexes, indexes[2:]):
            add(a, b, "same_row")
            add(b, a, "same_row")

    for indexes in by_col.values():
        indexes.sort(key=lambda idx: cells[idx].bbox.cy)
        for up, down in zip(indexes, indexes[1:]):
            add(up, down, "down")
            add(down, up, "up")
        for a, b in zip(indexes, indexes[2:]):
            add(a, b, "same_col")
            add(b, a, "same_col")

    if not edges:
        edges = [(idx, idx) for idx in range(len(cells))]
        attrs = [[0.0] * 12 for _ in cells]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(attrs, dtype=torch.float32)
    return edge_index, edge_attr


def build_page_graph(
    cells: Sequence[CellRecord],
    encoder: TextEmbeddingEncoder,
    roles: RoleVocabulary,
    max_candidates: int,
    llm_name: str = "__LLM__",
    include_targets: bool = True,
) -> Data:
    if not cells:
        raise ValueError("빈 셀 목록으로 그래프를 만들 수 없습니다.")
    raw_texts = [cell.raw_text for cell in cells]
    text_emb = encoder.encode(raw_texts)
    extras = np.asarray([_node_extra(cell) for cell in cells], dtype=np.float32)
    x = torch.from_numpy(np.concatenate([text_emb, extras], axis=1))

    candidate_texts: list[str] = []
    for cell in cells:
        candidates = list(cell.candidates)
        if len(candidates) < max_candidates:
            candidates += [Candidate("__PAD__", "pad", 0.0)] * (max_candidates - len(candidates))
        candidate_texts.extend(c.text for c in candidates[:max_candidates])
    candidate_emb = encoder.encode(candidate_texts).reshape(len(cells), max_candidates, -1)

    candidate_extra: list[list[list[float]]] = []
    candidate_mask: list[list[bool]] = []
    candidate_targets: list[int] = []
    error_targets: list[float] = []
    role_targets: list[int] = []
    supervision_mask: list[bool] = []
    role_map = roles.to_id

    for cell in cells:
        candidates = list(cell.candidates)[:max_candidates]
        candidate_mask.append([True] * len(candidates) + [False] * (max_candidates - len(candidates)))
        padded = candidates + [Candidate("__PAD__", "pad", 0.0)] * (max_candidates - len(candidates))
        candidate_extra.append([_candidate_extra(c, cell.raw_text) if c.source != "pad" else [0.0] * 10 for c in padded])

        if include_targets:
            supervised = bool(cell.reviewed)
            supervision_mask.append(supervised)
            if not supervised:
                candidate_targets.append(-100)
                error_targets.append(0.0)
                role_targets.append(-100)
            else:
                gt = normalize_text(cell.gt_text)
                target = None
                if not gt:
                    target = next((i for i, c in enumerate(candidates) if c.text == "__EMPTY__"), None)
                else:
                    gt_key = compact_text(gt)
                    target = next(
                        (i for i, c in enumerate(candidates) if c.text not in {llm_name, "__EMPTY__"} and compact_text(c.text) == gt_key),
                        None,
                    )
                if target is None:
                    target = next((i for i, c in enumerate(candidates) if c.text == llm_name), 0)
                candidate_targets.append(int(target))
                error_targets.append(float(compact_text(cell.raw_text) != compact_text(gt)))
                role_targets.append(int(role_map.get(cell.role, role_map.get("unknown", 0))))

    candidate_extra_arr = np.asarray(candidate_extra, dtype=np.float32)
    candidate_x = torch.from_numpy(np.concatenate([candidate_emb, candidate_extra_arr], axis=2))
    edge_index, edge_attr = build_edges(cells)
    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        candidate_x=candidate_x,
        candidate_mask=torch.tensor(candidate_mask, dtype=torch.bool),
    )
    if include_targets:
        data.candidate_target = torch.tensor(candidate_targets, dtype=torch.long)
        data.error_target = torch.tensor(error_targets, dtype=torch.float32)
        data.role_target = torch.tensor(role_targets, dtype=torch.long)
        data.supervision_mask = torch.tensor(supervision_mask, dtype=torch.bool)
    data.document_id = cells[0].document_id
    data.page_index = int(cells[0].page_index)
    data.cell_metadata_json = json.dumps(
        [
            {
                "row": c.row,
                "col": c.col,
                "raw_text": c.raw_text,
                "gt_text": c.gt_text,
                "role": c.role,
                "candidates": [candidate.text for candidate in c.candidates[:max_candidates]],
            }
            for c in cells
        ],
        ensure_ascii=False,
    )
    return data


def save_graphs(graphs: Iterable[Data], output_dir: str | Path) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for graph in graphs:
        path = output_dir / f"{graph.document_id}_p{int(graph.page_index) + 1:03d}.pt"
        torch.save(graph, path)
        paths.append(path)
    return paths
