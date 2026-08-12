from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .utils import normalize_text, normalized_edit_distance


SYSTEM_PROMPT = """당신은 광산현장 표 기반 수기 문서의 OCR 교정 모델입니다.
입력에는 현재 셀의 OCR 텍스트, 셀 역할, 같은 행/열의 주변 셀, GNN 후보, 광산 용어 검색 결과가 제공됩니다.

규칙:
1. 원문에 없는 사실, 설명, 단위, 장비명, 번호를 새로 만들지 않습니다.
2. 차량번호, 장비 모델명, 날짜, 수량, 영문+숫자 식별자는 후보나 주변 문맥의 명확한 근거가 없으면 변경하지 않습니다.
3. 문장/구의 길이와 형식을 유지하고 OCR 오인식 및 띄어쓰기만 보수적으로 수정합니다.
4. 빈 셀은 빈 문자열로 유지합니다.
5. 출력은 다른 설명 없이 JSON 한 개만 반환합니다.
출력 형식: {"text":"교정 결과", "action":"keep 또는 correct"}
"""


def build_user_payload(
    text: str,
    role: str,
    row_context: Iterable[str],
    col_context: Iterable[str],
    candidates: Iterable[str],
    retrieved_terms: Iterable[dict[str, str]],
    protected_tokens: Iterable[str],
) -> str:
    payload = {
        "ocr_text": normalize_text(text),
        "cell_role": role,
        "row_context": [normalize_text(v) for v in row_context if normalize_text(v)],
        "column_context": [normalize_text(v) for v in col_context if normalize_text(v)],
        "gnn_candidates": [normalize_text(v) for v in candidates if normalize_text(v) and v not in {"__LLM__", "__EMPTY__"}],
        "retrieved_mining_terms": list(retrieved_terms),
        "protected_tokens": list(protected_tokens),
    }
    return json.dumps(payload, ensure_ascii=False)


def extract_protected_tokens(text: str, regexes: Iterable[str]) -> list[str]:
    tokens: list[str] = []
    for pattern in regexes:
        for match in re.finditer(pattern, text or ""):
            token = match.group(0).strip()
            if token and token not in tokens:
                tokens.append(token)
    return tokens


def validate_correction(
    original: str,
    corrected: str,
    protected_tokens: Iterable[str],
    max_edit_ratio: float,
    supported_candidates: Iterable[str] = (),
) -> tuple[bool, str]:
    original = normalize_text(original)
    corrected = normalize_text(corrected)
    if not original and corrected:
        return False, "empty_cell_hallucination"
    if "\n" in corrected and "\n" not in original:
        return False, "new_line_added"
    if normalized_edit_distance(original, corrected) > max_edit_ratio:
        candidate_keys = {normalize_text(c) for c in supported_candidates}
        if corrected not in candidate_keys:
            return False, "edit_ratio_exceeded"
    for token in protected_tokens:
        if token in original and token not in corrected:
            supported = any(token in normalize_text(c) for c in supported_candidates)
            if not supported:
                return False, f"protected_token_changed:{token}"
    return True, "accepted"


def parse_json_response(text: str) -> dict[str, str]:
    text = text.strip()
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if not match:
        return {"text": text.splitlines()[0] if text else "", "action": "correct"}
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"text": text.splitlines()[0] if text else "", "action": "correct"}
    return {"text": str(obj.get("text", "")), "action": str(obj.get("action", "correct"))}


class ExaoneCorrector:
    def __init__(
        self,
        base_model: str,
        adapter_dir: str | Path | None = None,
        merged_dir: str | Path | None = None,
        max_input_tokens: int = 1024,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        load_in_4bit: bool = False,
    ) -> None:
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.base_model = os.getenv("EXAONE_BASE_MODEL", base_model)
        adapter = Path(adapter_dir) if adapter_dir else None
        merged = Path(merged_dir) if merged_dir else None
        model_path = str(merged) if merged and merged.exists() else self.base_model
        hf_token = os.getenv("HF_TOKEN") or None
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, token=hf_token)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "token": hf_token,
            "device_map": "auto" if torch.cuda.is_available() else None,
            "dtype": dtype if torch.cuda.is_available() else torch.float32,
            "low_cpu_mem_usage": True,
        }
        if load_in_4bit and torch.cuda.is_available():
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
        if merged is None or not merged.exists():
            if not adapter or not adapter.exists():
                raise FileNotFoundError(f"EXAONE LoRA adapter가 없습니다: {adapter}")
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter))
        self.model.eval()

    @torch.inference_mode()
    def correct(self, user_payload: str) -> dict[str, str]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        encoded = self.tokenizer(
            prompt_text,
            add_special_tokens=False,
            return_tensors="pt",
        )

        device = next(self.model.parameters()).device
        input_ids = encoded["input_ids"][:, -self.max_input_tokens :].to(device)
        attention_mask = encoded["attention_mask"][:, -self.max_input_tokens :].to(device)
        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if self.temperature > 0:
            generation_kwargs["temperature"] = max(self.temperature, 1e-5)
        output = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_kwargs,
        )
        generated = self.tokenizer.decode(output[0, input_ids.shape[1] :], skip_special_tokens=True)
        return parse_json_response(generated)
