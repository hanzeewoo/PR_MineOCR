from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .schema import BBox, OCRWord
from .utils import sha256_file


class ClovaConfigurationError(RuntimeError):
    pass


class ClovaOCRClient:
    def __init__(
        self,
        invoke_url: str | None = None,
        secret: str | None = None,
        timeout: int = 90,
        retries: int = 3,
        cache_dir: str | Path | None = None,
        enable_table_detection: bool = True,
    ) -> None:
        self.invoke_url = (invoke_url or os.getenv("CLOVA_OCR_INVOKE_URL", "")).strip()
        self.secret = (secret or os.getenv("CLOVA_OCR_SECRET", "")).strip()
        self.timeout = timeout
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.enable_table_detection = enable_table_detection
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        retry = Retry(
            total=retries,
            connect=retries,
            read=retries,
            status=retries,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"POST"}),
            raise_on_status=False,
        )
        self.session = requests.Session()
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    def validate(self) -> None:
        if not self.invoke_url or not self.secret:
            raise ClovaConfigurationError(
                "CLOVA_OCR_INVOKE_URL과 CLOVA_OCR_SECRET이 필요합니다. "
                "노출된 기존 Secret은 재사용하지 말고 새 키를 .env 또는 셸 환경변수로 설정하십시오."
            )

    def _cache_path(self, image_path: Path) -> Path | None:
        if not self.cache_dir:
            return None
        key = sha256_file(image_path)
        return self.cache_dir / f"{key}.json"

    def recognize(self, image_path: str | Path, use_cache: bool = True) -> dict[str, Any]:
        self.validate()
        image_path = Path(image_path)
        cache_path = self._cache_path(image_path)
        if use_cache and cache_path and cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))

        suffix = image_path.suffix.lower().lstrip(".")
        if suffix == "jpg":
            suffix = "jpeg"
        if suffix not in {"jpeg", "png", "tif", "tiff", "pdf"}:
            raise ValueError(f"CLOVA에 지원하지 않는 형식입니다: {image_path.suffix}")

        payload = {
            "version": "V2",
            "requestId": str(uuid.uuid4()),
            "timestamp": int(time.time() * 1000),
            "lang": "ko",
            "images": [
                {
                    "format": suffix,
                    "name": image_path.stem,
                    "enableTableDetection": self.enable_table_detection,
                }
            ],
        }
        headers = {"X-OCR-SECRET": self.secret}
        with image_path.open("rb") as f:
            response = self.session.post(
                self.invoke_url,
                headers=headers,
                files={
                    "file": (image_path.name, f, "application/octet-stream"),
                    "message": (None, json.dumps(payload), "application/json"),
                },
                timeout=self.timeout,
            )
        if response.status_code != 200:
            body = response.text[:1000]
            raise RuntimeError(f"CLOVA OCR 실패 HTTP {response.status_code}: {body}")
        data = response.json()
        images = data.get("images") or []
        if not images or images[0].get("inferResult") not in {"SUCCESS", None}:
            raise RuntimeError(f"CLOVA OCR 응답 오류: {images[0] if images else data}")
        if cache_path:
            cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return data


def _bbox_from_vertices(vertices: list[dict[str, Any]]) -> BBox:
    xs = [float(v.get("x", 0.0)) for v in vertices]
    ys = [float(v.get("y", 0.0)) for v in vertices]
    return BBox(min(xs), min(ys), max(xs), max(ys))


def parse_words(response: dict[str, Any]) -> list[OCRWord]:
    images = response.get("images") or []
    if not images:
        return []
    words: list[OCRWord] = []
    for field in images[0].get("fields", []):
        text = str(field.get("inferText", "")).strip()
        vertices = field.get("boundingPoly", {}).get("vertices", [])
        if not text or len(vertices) < 4:
            continue
        words.append(
            OCRWord(
                text=text,
                confidence=float(field.get("inferConfidence", 0.0)),
                bbox=_bbox_from_vertices(vertices),
                line_break=bool(field.get("lineBreak", False)),
                source="clova",
            )
        )
    return words
