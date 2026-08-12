#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from types import MethodType

import torch
from datasets import Dataset
from dotenv import load_dotenv
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from mining_ai.config import load_config
from mining_ai.utils import read_jsonl, seed_everything


class CompletionDataset(torch.utils.data.Dataset):
    """Assistant 응답 부분에만 loss를 주는 EXAONE SFT 데이터셋."""

    def __init__(self, rows: list[dict], tokenizer, max_length: int) -> None:
        self.items: list[dict[str, list[int]]] = []
        skipped = 0

        for row_index, row in enumerate(rows):
            messages = row.get("messages") or []

            if len(messages) < 2 or messages[-1].get("role") != "assistant":
                skipped += 1
                continue

            prompt_messages = messages[:-1]

            # EXAONE chat template을 먼저 문자열로 렌더링
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            full_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

            # 문자열을 명시적으로 정수 토큰 ID로 변환
            prompt_ids = self._encode_text(
                tokenizer,
                prompt_text,
                f"prompt[{row_index}]",
            )

            full_ids = self._encode_text(
                tokenizer,
                full_text,
                f"full[{row_index}]",
            )

            # prompt와 full 대화의 공통 prefix 길이 탐색
            prefix_len = 0

            for prompt_id, full_id in zip(prompt_ids, full_ids):
                if prompt_id != full_id:
                    break

                prefix_len += 1

            # 템플릿 구조가 정확히 맞지 않을 경우 안전한 fallback
            if prefix_len == 0 or prefix_len < min(8, len(prompt_ids)):
                completion = str(messages[-1].get("content", ""))
                eos = tokenizer.eos_token or ""

                completion_ids = self._encode_text(
                    tokenizer,
                    completion + eos,
                    f"completion[{row_index}]",
                )

                input_ids = prompt_ids + completion_ids
                labels = [-100] * len(prompt_ids) + completion_ids
            else:
                input_ids = full_ids
                labels = [-100] * prefix_len + full_ids[prefix_len:]

            # 앞쪽 문맥부터 잘라 assistant 정답을 최대한 보존
            if len(input_ids) > max_length:
                overflow = len(input_ids) - max_length
                input_ids = input_ids[overflow:]
                labels = labels[overflow:]

            # assistant 학습 대상이 전혀 남지 않은 샘플은 제외
            if not input_ids or all(label == -100 for label in labels):
                skipped += 1
                continue

            self.items.append(
                {
                    "input_ids": input_ids,
                    "labels": labels,
                    "attention_mask": [1] * len(input_ids),
                }
            )

        if skipped:
            print(f"토큰화 제외 샘플: {skipped}")

    @staticmethod
    def _encode_text(tokenizer, text: str, field_name: str) -> list[int]:
        encoded = tokenizer(
            str(text),
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )

        ids = encoded["input_ids"]

        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().tolist()

        if isinstance(ids, tuple):
            ids = list(ids)

        if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], list):
            ids = ids[0]

        if not isinstance(ids, list):
            raise TypeError(
                f"{field_name} input_ids 타입이 list가 아닙니다: "
                f"{type(ids).__name__}"
            )

        if not all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in ids
        ):
            bad = next(
                value
                for value in ids
                if not isinstance(value, int)
                or isinstance(value, bool)
            )

            raise TypeError(
                f"{field_name} input_ids에 정수가 아닌 값이 있습니다: "
                f"{type(bad).__name__} {bad!r}"
            )

        return ids

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.items[idx]


@dataclass
class CompletionCollator:
    tokenizer: Any
    pad_to_multiple_of: int = 8

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            max_len = ((max_len + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of
        input_ids, attention_masks, labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.tokenizer.pad_token_id] * pad)
            attention_masks.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }




def expose_exaone_embedding_api(model: Any) -> Any:
    """PEFT/gradient-checkpointing compatibility for EXAONE custom code.

    EXAONE 3.5 stores token embeddings at ``model.transformer.wte`` and the
    language-model head at ``model.lm_head``. Some releases of the remote
    model code do not implement the standard Transformers embedding accessors,
    while recent PEFT versions require them to inspect tied weights.
    """
    transformer = getattr(model, "transformer", None)
    wte = getattr(transformer, "wte", None) if transformer is not None else None
    lm_head = getattr(model, "lm_head", None)

    if wte is None:
        raise RuntimeError(
            "EXAONE 입력 임베딩(model.transformer.wte)을 찾지 못했습니다. "
            "현재 모델 구조를 확인하십시오."
        )
    if lm_head is None:
        raise RuntimeError(
            "EXAONE 출력 헤드(model.lm_head)를 찾지 못했습니다. "
            "현재 모델 구조를 확인하십시오."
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

    # Patch both the causal-LM wrapper and its base transformer.  Patching the
    # inner model is important because PreTrainedModel may delegate to it.
    model.get_input_embeddings = MethodType(_outer_get_input_embeddings, model)
    model.set_input_embeddings = MethodType(_outer_set_input_embeddings, model)
    model.get_output_embeddings = MethodType(_outer_get_output_embeddings, model)
    model.set_output_embeddings = MethodType(_outer_set_output_embeddings, model)
    transformer.get_input_embeddings = MethodType(_inner_get_input_embeddings, transformer)
    transformer.set_input_embeddings = MethodType(_inner_set_input_embeddings, transformer)

    # The 2.4B checkpoint declares tied word embeddings.  Keep the loaded
    # relationship intact and let Transformers re-tie only when needed.
    if bool(getattr(model.config, "tie_word_embeddings", False)):
        try:
            model.tie_weights()
        except Exception as exc:
            print(f"경고: tied embedding 재확인 실패(계속 진행): {exc}")

    if model.get_input_embeddings() is None:
        raise RuntimeError("EXAONE 입력 임베딩 호환성 패치에 실패했습니다.")
    return model


def training_args_compat(**kwargs) -> TrainingArguments:
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params and "evaluation_strategy" in kwargs:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    elif "evaluation_strategy" in params and "eval_strategy" in kwargs:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    accepted = {k: v for k, v in kwargs.items() if k in params}
    return TrainingArguments(**accepted)


def main() -> None:
    parser = argparse.ArgumentParser(description="EXAONE 3.5 2.4B를 광산 OCR 교정 데이터로 QLoRA 학습합니다.")
    parser.add_argument("dataset_dir", help="workspace/llm_dataset")
    parser.add_argument("--config", default=str(PROJECT / "config/default.yaml"))
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    args = parser.parse_args()

    load_dotenv(PROJECT / ".env")
    cfg = load_config(args.config, args.project_root)
    seed = int(cfg.section("training").get("seed", 42))
    seed_everything(seed)
    if not torch.cuda.is_available():
        raise SystemExit(
            "QLoRA 학습에는 CUDA GPU가 필요합니다. 현재 torch.cuda.is_available()=False입니다.\n"
            "NVIDIA 드라이버와 PyTorch CUDA wheel 버전을 맞춘 후 다시 실행하십시오.\n"
            "확인: nvidia-smi && python -c \"import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())\""
        )

    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    train_rows = read_jsonl(dataset_dir / "train.jsonl")
    valid_rows = read_jsonl(dataset_dir / "valid.jsonl")
    if not train_rows or not valid_rows:
        raise SystemExit("train/valid 데이터가 필요합니다.")

    llm_cfg = cfg.section("llm")
    base_model = args.base_model or os.getenv("EXAONE_BASE_MODEL") or str(llm_cfg.get("base_model"))
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else cfg.paths.llm_adapter_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.getenv("HF_TOKEN") or None

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, token=hf_token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        trust_remote_code=True,
        token=hf_token,
        device_map="auto",
        quantization_config=quantization,
        dtype=compute_dtype,
        low_cpu_mem_usage=True,
    )
    model = expose_exaone_embedding_api(model)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    train_dataset = CompletionDataset(train_rows, tokenizer, args.max_length)
    valid_dataset = CompletionDataset(valid_rows, tokenizer, args.max_length)
    print(f"tokenized train={len(train_dataset):,}, valid={len(valid_dataset):,}")
    if not train_dataset or not valid_dataset:
        raise SystemExit("토큰화 후 학습 데이터가 비었습니다. max-length와 데이터 형식을 확인하십시오.")

    train_args = training_args_compat(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=compute_dtype == torch.bfloat16,
        fp16=compute_dtype == torch.float16,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        report_to="none",
        remove_unused_columns=False,
        seed=seed,
        data_seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=CompletionCollator(tokenizer),
    )
    result = trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    metrics = dict(result.metrics)
    metrics.update(trainer.evaluate())
    (output_dir / "training_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "training_manifest.json").write_text(
        json.dumps(
            {
                "base_model": base_model,
                "dataset_dir": str(dataset_dir),
                "train_examples": len(train_dataset),
                "valid_examples": len(valid_dataset),
                "max_length": args.max_length,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "compute_dtype": str(compute_dtype),
                "seed": seed,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"adapter saved: {output_dir}")


if __name__ == "__main__":
    main()
