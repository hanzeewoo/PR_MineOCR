from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_int(self) -> tuple[int, int, int, int]:
        return tuple(int(round(v)) for v in (self.x1, self.y1, self.x2, self.y2))

    def normalized(self, width: int, height: int) -> list[float]:
        return [
            self.x1 / max(width, 1),
            self.y1 / max(height, 1),
            self.x2 / max(width, 1),
            self.y2 / max(height, 1),
        ]

    def intersection_ratio(self, other: "BBox") -> float:
        x1, y1 = max(self.x1, other.x1), max(self.y1, other.y1)
        x2, y2 = min(self.x2, other.x2), min(self.y2, other.y2)
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        return inter / max(self.area, 1e-6)


@dataclass
class OCRWord:
    text: str
    confidence: float
    bbox: BBox
    line_break: bool = False
    source: str = "clova"


@dataclass
class Candidate:
    text: str
    source: str
    prior: float = 0.0
    term: str | None = None
    description: str | None = None


@dataclass
class CellRecord:
    document_id: str
    source_file: str
    page_index: int
    page_width: int
    page_height: int
    row: int
    col: int
    bbox: BBox
    raw_text: str = ""
    raw_confidence: float = 0.0
    role: str = "unknown"
    candidates: list[Candidate] = field(default_factory=list)
    selected_text: str = ""
    gnn_error_probability: float | None = None
    gnn_candidate_index: int | None = None
    llm_used: bool = False
    final_text: str = ""
    gt_text: str = ""
    reviewed: bool = False
    crop_path: str = ""
    page_image_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "CellRecord":
        data = dict(obj)
        bbox = data.get("bbox", {})
        data["bbox"] = bbox if isinstance(bbox, BBox) else BBox(**bbox)
        data["candidates"] = [
            c if isinstance(c, Candidate) else Candidate(**c) for c in data.get("candidates", [])
        ]
        return cls(**data)
