from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import torch

from .clova import ClovaOCRClient, parse_words
from .config import AppConfig
from .gnn_model import load_checkpoint
from .graph import RoleVocabulary, TextEmbeddingEncoder, build_page_graph
from .layout import PageImage, assign_words_generic, assign_words_to_grid, detect_table_grid, preprocess_for_ocr, render_document
from .llm import ExaoneCorrector, build_user_payload, extract_protected_tokens, validate_correction
from .outputs import write_audit_csv, write_excel, write_json, write_searchable_pdf
from .schema import Candidate, CellRecord, OCRWord
from .terms import MiningTermIndex, build_candidates, infer_role
from .utils import normalize_text, safe_filename


class MiningOCRPipeline:
    def __init__(self, cfg: AppConfig, logger: logging.Logger | None = None) -> None:
        self.cfg = cfg
        self.logger = logger or logging.getLogger("mining_ai")
        self.ocr_cfg = cfg.section("ocr")
        self.layout_cfg = cfg.section("layout")
        self.cand_cfg = cfg.section("candidate_generation")
        self.gnn_cfg = cfg.section("gnn")
        self.llm_cfg = cfg.section("llm")
        self.terms = MiningTermIndex.from_jsonl(cfg.paths.terms_path)
        if not cfg.paths.gnn_checkpoint.exists():
            raise FileNotFoundError(
                f"GNN 체크포인트가 없습니다: {cfg.paths.gnn_checkpoint}\n"
                "01_bootstrap_dataset.py -> annotation_app.py -> 02_build_graph_dataset.py -> 03_train_gnn.py 순서로 학습하십시오."
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gnn, self.gnn_payload = load_checkpoint(str(cfg.paths.gnn_checkpoint), self.device)
        metadata = self.gnn_payload.get("metadata", {})
        roles = metadata.get("roles") or cfg.section("roles").get("labels", ["unknown"])
        self.roles = RoleVocabulary(list(roles))
        encoder_name = str(metadata.get("text_encoder") or cfg.section("text_encoder").get("model_name_or_path"))
        # Keep the text encoder on CPU to reserve GPU memory for EXAONE.
        self.encoder = TextEmbeddingEncoder(
            encoder_name,
            device="cpu",
            batch_size=int(cfg.section("text_encoder").get("batch_size", 64)),
            normalize=bool(cfg.section("text_encoder").get("normalize_embeddings", True)),
        )
        if self.gnn.config.node_dim != self.encoder.embedding_dim + 16:
            raise ValueError(
                f"GNN 입력 차원({self.gnn.config.node_dim})과 텍스트 인코더({self.encoder.embedding_dim}+16)가 다릅니다. "
                "학습 시 사용한 encoder를 설정하십시오."
            )
        self.clova = ClovaOCRClient(
            timeout=int(self.ocr_cfg.get("request_timeout_sec", 90)),
            retries=int(self.ocr_cfg.get("max_retries", 3)),
            cache_dir=cfg.paths.workspace_dir / "cache" / "clova",
            enable_table_detection=bool(self.ocr_cfg.get("enable_table_detection", True)),
        )
        self._llm: ExaoneCorrector | None = None

    def _get_llm(self) -> ExaoneCorrector:
        if self._llm is None:
            adapter_exists = self.cfg.paths.llm_adapter_dir.exists()
            merged_exists = self.cfg.paths.llm_merged_dir.exists()
            if not adapter_exists and not merged_exists:
                raise FileNotFoundError(
                    f"EXAONE 광산 OCR 모델이 없습니다: {self.cfg.paths.llm_adapter_dir}\n"
                    "04_prepare_llm_dataset.py -> 05_train_exaone_qlora.py를 실행하십시오."
                )
            self._llm = ExaoneCorrector(
                base_model=str(self.llm_cfg.get("base_model")),
                adapter_dir=self.cfg.paths.llm_adapter_dir,
                merged_dir=self.cfg.paths.llm_merged_dir,
                max_input_tokens=int(self.llm_cfg.get("max_input_tokens", 1024)),
                max_new_tokens=int(self.llm_cfg.get("max_new_tokens", 96)),
                temperature=float(self.llm_cfg.get("temperature", 0.0)),
                load_in_4bit=not merged_exists,
            )
        return self._llm

    @staticmethod
    def _words_to_text(words: list[OCRWord]) -> tuple[str, float]:
        if not words:
            return "", 0.0
        words = sorted(words, key=lambda w: (w.bbox.cy, w.bbox.x1))
        text = normalize_text(" ".join(w.text for w in words))
        confidence = sum(w.confidence for w in words) / len(words)
        return text, float(confidence)

    def _crop_retry(self, cells: list[CellRecord]) -> None:
        threshold = float(self.ocr_cfg.get("crop_retry_threshold", 0.62))
        max_count = int(self.ocr_cfg.get("crop_retry_max_per_page", 12))
        targets = sorted(
            [c for c in cells if c.raw_text and c.raw_confidence < threshold and Path(c.crop_path).exists()],
            key=lambda c: c.raw_confidence,
        )[:max_count]
        for cell in targets:
            try:
                response = self.clova.recognize(cell.crop_path, use_cache=bool(self.ocr_cfg.get("cache", True)))
                text, conf = self._words_to_text(parse_words(response))
                if text and normalize_text(text) != normalize_text(cell.raw_text):
                    cell.candidates.insert(1, Candidate(text=text, source="clova_crop", prior=conf))
                    cell.metadata["crop_retry"] = {"text": text, "confidence": conf}
            except Exception as e:
                cell.metadata["crop_retry_error"] = str(e)

    def _prepare_page(self, page: PageImage, run_dir: Path) -> list[CellRecord]:
        image = cv2.imread(str(page.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"페이지 이미지를 읽지 못했습니다: {page.image_path}")
        normalized = preprocess_for_ocr(image)
        normalized_path = run_dir / "normalized" / page.image_path.name
        normalized_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(normalized_path), normalized)
        normalized_page = PageImage(page.source_file, page.document_id, page.page_index, normalized_path, normalized.shape[1], normalized.shape[0])
        response = self.clova.recognize(normalized_path, use_cache=bool(self.ocr_cfg.get("cache", True)))
        words = parse_words(response)
        grid = detect_table_grid(
            normalized,
            min_horizontal_line_ratio=float(self.layout_cfg.get("min_horizontal_line_ratio", 0.32)),
            min_vertical_line_ratio=float(self.layout_cfg.get("min_vertical_line_ratio", 0.28)),
            line_cluster_gap_px=int(self.layout_cfg.get("line_cluster_gap_px", 6)),
        )
        crop_dir = run_dir / "crops" / page.document_id
        if grid:
            cells = assign_words_to_grid(
                normalized_page,
                words,
                grid,
                crop_dir,
                inner_margin=int(self.layout_cfg.get("cell_inner_margin_px", 5)),
            )
            total_cols = grid.cols
        else:
            cells = assign_words_generic(normalized_page, words, crop_dir)
            total_cols = max((c.col for c in cells), default=-1) + 1
        by_col: dict[int, list[str]] = defaultdict(list)
        for cell in cells:
            cell.metadata["total_cols"] = total_cols
            cell.role = infer_role(cell, total_cols)
            if cell.raw_text and not cell.metadata.get("outside_region"):
                by_col[cell.col].append(cell.raw_text)
        for cell in cells:
            cell.candidates = build_candidates(
                cell,
                self.terms,
                max_candidates=int(self.cand_cfg.get("max_candidates", 8)),
                dictionary_top_k=int(self.cand_cfg.get("dictionary_top_k", 4)),
                max_normalized_distance=float(self.cand_cfg.get("dictionary_max_normalized_distance", 0.46)),
                neighbor_values=[v for v in by_col[cell.col] if v != cell.raw_text],
                llm_name=str(self.gnn_cfg.get("llm_candidate_name", "__LLM__")),
            )
        self._crop_retry(cells)
        max_candidates = int(self.cand_cfg.get("max_candidates", 8))
        llm_name = str(self.gnn_cfg.get("llm_candidate_name", "__LLM__"))
        for cell in cells:
            # Preserve the defer candidate if crop retry grew the list.
            defer = [c for c in cell.candidates if c.text == llm_name]
            cell.candidates = [c for c in cell.candidates if c.text != llm_name][: max_candidates - 1] + defer[:1]
        return cells

    def _run_gnn(self, cells: list[CellRecord]) -> None:
        graph = build_page_graph(
            cells,
            self.encoder,
            self.roles,
            max_candidates=int(self.cand_cfg.get("max_candidates", 8)),
            llm_name=str(self.gnn_cfg.get("llm_candidate_name", "__LLM__")),
            include_targets=False,
        ).to(self.device)
        with torch.inference_mode():
            out = self.gnn(graph)
        probs = torch.sigmoid(out["error_logits"]).cpu().tolist()
        candidate_idx = out["candidate_logits"].argmax(-1).cpu().tolist()
        threshold = float(self.gnn_cfg.get("error_threshold", 0.5))
        for cell, prob, idx in zip(cells, probs, candidate_idx):
            cell.gnn_error_probability = float(prob)
            cell.gnn_candidate_index = int(idx)
            selected = cell.candidates[idx].text if idx < len(cell.candidates) else cell.raw_text
            # Error head acts as a conservative gate against unnecessary changes.
            if prob < threshold and selected not in {"__EMPTY__", "__LLM__"}:
                selected = cell.raw_text
            if selected == "__EMPTY__":
                selected = ""
            cell.selected_text = selected
            cell.final_text = cell.raw_text if selected == "__LLM__" else selected

    def _run_llm(self, cells: list[CellRecord]) -> None:
        llm_name = str(self.gnn_cfg.get("llm_candidate_name", "__LLM__"))
        regexes = list(self.llm_cfg.get("protected_identifier_regexes", []))
        max_edit = float(self.llm_cfg.get("max_edit_ratio", 0.55))
        by_row: dict[int, list[CellRecord]] = defaultdict(list)
        by_col: dict[int, list[CellRecord]] = defaultdict(list)
        for cell in cells:
            by_row[cell.row].append(cell)
            by_col[cell.col].append(cell)
        pending = [c for c in cells if c.candidates and c.gnn_candidate_index is not None and c.candidates[c.gnn_candidate_index].text == llm_name]
        if not pending:
            return
        llm = self._get_llm()
        for cell in pending:
            row_ctx = [c.selected_text or c.raw_text for c in sorted(by_row[cell.row], key=lambda c: c.col) if c is not cell]
            col_ctx = [c.selected_text or c.raw_text for c in sorted(by_col[cell.col], key=lambda c: c.row) if c is not cell]
            hits = self.terms.search_safe(cell.raw_text, limit=int(self.llm_cfg.get("retrieval_terms", 5)))
            retrieved = [{"term": term.display_term, "description": term.description[:260]} for term, _ in hits]
            candidates = [c.text for c in cell.candidates]
            protected = extract_protected_tokens(cell.raw_text, regexes)
            payload = build_user_payload(cell.raw_text, cell.role, row_ctx, col_ctx, candidates, retrieved, protected)
            result = llm.correct(payload)
            corrected = normalize_text(result.get("text", ""))
            accepted, reason = validate_correction(cell.raw_text, corrected, protected, max_edit, candidates)
            cell.llm_used = True
            cell.metadata["llm_raw_result"] = result
            cell.metadata["llm_validation"] = reason
            cell.final_text = corrected if accepted else cell.raw_text

    def process(self, input_path: str | Path) -> dict[str, Any]:
        source = Path(input_path).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(source)
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = self.cfg.paths.complete_dir / f"{safe_filename(source.stem)}_{run_id}"
        pages_dir = run_dir / "pages"
        pages = render_document(source, pages_dir, dpi=int(self.ocr_cfg.get("render_dpi", 300)))
        results: dict[int, list[CellRecord]] = {}
        started = time.time()
        for page in pages:
            self.logger.info("page %d/%d OCR", page.page_index + 1, len(pages))
            cells = self._prepare_page(page, run_dir)
            self._run_gnn(cells)
            self._run_llm(cells)
            results[page.page_index] = cells
        metadata = {
            "source": str(source),
            "run_id": run_id,
            "pages": len(pages),
            "elapsed_sec": round(time.time() - started, 3),
            "gnn_checkpoint": str(self.cfg.paths.gnn_checkpoint),
            "llm_adapter": str(self.cfg.paths.llm_adapter_dir),
            "llm_merged": str(self.cfg.paths.llm_merged_dir),
            "clova_cache": str(self.cfg.paths.workspace_dir / "cache" / "clova"),
        }
        base = safe_filename(source.stem)
        excel = write_excel(run_dir / f"{base}_final.xlsx", results)
        json_path = write_json(run_dir / f"{base}_final.json", results, metadata)
        audit = write_audit_csv(run_dir / f"{base}_audit.csv", results)
        pdf_path, pdf_message = write_searchable_pdf(source, run_dir / f"{base}_searchable.pdf", results)
        metadata.update(
            {
                "excel": str(excel),
                "json": str(json_path),
                "audit": str(audit),
                "searchable_pdf": str(pdf_path) if pdf_path else None,
                "searchable_pdf_message": pdf_message,
            }
        )
        (run_dir / "run_summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"run_dir": run_dir, "metadata": metadata, "pages": results}
