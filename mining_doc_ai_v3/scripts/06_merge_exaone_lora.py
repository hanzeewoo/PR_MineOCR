#!/usr/bin/env
# 
# python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import MethodType
from typing import Any

import torch
from dotenv import load_dotenv
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def expose_exaone_embedding_api(model: Any) -> Any:
    """Expose standard embedding accessors required by recent PEFT releases.

    EXAONE 3.5 keeps its token embeddings at ``model.transformer.wte`` and
    its output projection at ``model.lm_head``.  Some remote-code versions do
    not implement Transformers' standard get/set embedding methods, while
    PEFT calls them when inspecting tied weights during adapter loading.
    """
    transformer = getattr(model, "transformer", None)
    wte = getattr(transformer, "wte", None) if transformer is not None else None
    lm_head = getattr(model, "lm_head", None)

    if transformer is None or wte is None:
        raise RuntimeError(
            "EXAONE 입력 임베딩(model.transformer.wte)을 찾지 못했습니다. "
            "현재 EXAONE 모델 구조를 확인하십시오."
        )
    if lm_head is None:
        raise RuntimeError(
            "EXAONE 출력 헤드(model.lm_head)를 찾지 못했습니다. "
            "현재 EXAONE 모델 구조를 확인하십시오."
        )

    def _outer_get_input_embeddings(self):
        return self.transformer.wte

    def _outer_set_input_embeddings(self, value):
        self.transformer.wte = value

    def _outer_get_output_embeddings(self):
        return self.lm_head

    def _outer_set_output_embeddings(self, value):
        self.lm_head = value

    def _inner_get_input_embeddings(self):
        return self.wte

    def _inner_set_input_embeddings(self, value):
        self.wte = value

    model.get_input_embeddings = MethodType(_outer_get_input_embeddings, model)
    model.set_input_embeddings = MethodType(_outer_set_input_embeddings, model)
    model.get_output_embeddings = MethodType(_outer_get_output_embeddings, model)
    model.set_output_embeddings = MethodType(_outer_set_output_embeddings, model)
    transformer.get_input_embeddings = MethodType(_inner_get_input_embeddings, transformer)
    transformer.set_input_embeddings = MethodType(_inner_set_input_embeddings, transformer)

    if bool(getattr(model.config, "tie_word_embeddings", False)):
        try:
            model.tie_weights()
        except Exception as exc:
            print(f"경고: tied embedding 재연결 실패(계속 진행): {exc}")

    if model.get_input_embeddings() is None:
        raise RuntimeError("EXAONE 입력 임베딩 호환성 패치에 실패했습니다.")

    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EXAONE 기본/병합 모델에 LoRA 어댑터를 병합합니다."
    )
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="병합 장치. 기본값 cpu (VRAM 점유와 OOM 방지).",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float16",
    )
    args = parser.parse_args()

    project = Path(__file__).resolve().parents[1]
    load_dotenv(project / ".env")

    adapter_dir = Path(args.adapter_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not adapter_dir.exists():
        raise FileNotFoundError(f"LoRA 어댑터 폴더가 없습니다: {adapter_dir}")
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"adapter_config.json이 없습니다: {adapter_dir / 'adapter_config.json'}"
        )

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[args.dtype]

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda를 요청했지만 CUDA를 사용할 수 없습니다.")

    hf_token = os.getenv("HF_TOKEN") or None

    print(f"base model : {args.base_model}")
    print(f"adapter    : {adapter_dir}")
    print(f"output     : {output_dir}")
    print(f"device     : {args.device}")
    print(f"dtype      : {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        token=hf_token,
    )

    device_map = {"": args.device}
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        token=hf_token,
        device_map=device_map,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )

    # Must run before PeftModel.from_pretrained(), because recent PEFT checks
    # tied embedding modules while injecting/loading the adapter.
    model = expose_exaone_embedding_api(model)

    peft_model = PeftModel.from_pretrained(
        model,
        str(adapter_dir),
        is_trainable=False,
    )

    print("LoRA 병합 중...")
    merged = peft_model.merge_and_unload(
        progressbar=True,
        safe_merge=True,
    )

    merged = expose_exaone_embedding_api(merged)
    if bool(getattr(merged.config, "tie_word_embeddings", False)):
        try:
            merged.tie_weights()
        except Exception as exc:
            print(f"경고: 병합 후 tied embedding 재연결 실패: {exc}")

    output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(
        str(output_dir),
        safe_serialization=True,
        max_shard_size="4GB",
    )
    tokenizer.save_pretrained(str(output_dir))

    print(f"merged model saved: {output_dir}")


if __name__ == "__main__":
    main()
