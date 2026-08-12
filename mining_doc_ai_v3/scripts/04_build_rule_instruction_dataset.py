#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Iterable

DOMAIN_SYSTEM = """당신은 광산 현장 문서와 광산 용어에 특화된 언어모델입니다.
입력에 제공된 정보만 사용해 답하고, 없는 사실이나 번호를 만들지 마세요.
지시에서 요구한 형식을 지키고 불필요한 설명을 덧붙이지 마세요."""

OCR_SYSTEM = """당신은 광산현장 표 기반 수기 문서의 OCR 교정 모델입니다.
입력에는 현재 셀의 OCR 텍스트, 셀 역할, 같은 행/열의 주변 셀, OCR 후보 및 광산 용어가 제공됩니다.
규칙:
1. 원문에 없는 사실, 단위, 장비명, 번호를 새로 만들지 않습니다.
2. 차량번호, 장비 모델명, 날짜, 수량, 영문+숫자 식별자는 명확한 근거 없이 변경하지 않습니다.
3. 문장 또는 구의 형식을 유지하며 OCR 오인식과 띄어쓰기만 보수적으로 수정합니다.
4. 빈 셀은 빈 문자열로 유지합니다.
5. 출력은 JSON 한 개만 반환합니다.
출력 형식: {\"text\":\"교정 결과\",\"action\":\"keep 또는 correct\"}"""

TASK_WEIGHTS = {
    "ocr_correct": 0.24,
    "ocr_keep": 0.10,
    "term_canonicalization": 0.18,
    "term_definition": 0.10,
    "term_from_definition": 0.08,
    "keyword_extraction": 0.07,
    "row_correction": 0.10,
    "row_summary": 0.05,
    "row_qa": 0.05,
    "row_structuring": 0.03,
}

CHAR_CONFUSIONS = {
    "타": ["다", "하"], "다": ["타"], "펑": ["평"], "평": ["펑"],
    "브": ["부"], "레": ["네"], "배": ["베"], "베": ["배"],
    "터": ["더"], "누": ["뉴"], "유": ["우"], "압": ["앞"],
    "밋": ["미"], "션": ["선"], "림": ["림"], "고": ["구"],
    "관": ["권"], "권": ["관"], "기": ["기"], "어": ["여"],
    "오": ["요"], "수": ["슈"], "축": ["충"], "륜": ["윤"],
}

STOPWORDS = {
    "설명", "것", "경우", "위해", "대한", "통해", "있다", "있는", "한다", "된다", "말한다",
    "그리고", "또한", "또는", "등", "및", "중", "때문", "정도", "부분", "사용", "이용",
    "광산", "용어", "이것", "저것", "각각", "일반", "주로", "하나", "여러", "따라",
    "으로", "에서", "에게", "까지", "부터", "보다", "같은", "이러한", "이를", "그", "이",
}

INSTRUCTION_TEMPLATES = {
    "term_canonicalization": [
        "다음 OCR 후보 중 광산용어 사전에 맞는 올바른 용어만 출력하세요.",
        "다음 잘못 인식된 광산 용어를 표준 용어로 고치세요.",
        "다음 문자열을 광산용어 사전의 표준 표기로 정규화하세요.",
    ],
    "term_definition": [
        "다음 광산 용어에 대해 한 줄 정의를 작성하세요.",
        "다음 용어의 뜻을 한 문장으로 설명하세요.",
    ],
    "term_from_definition": [
        "다음 설명에 해당하는 광산 용어만 출력하세요.",
        "설명을 읽고 알맞은 광산 용어를 답하세요.",
    ],
    "keyword_extraction": [
        "다음 설명에서 핵심 키워드를 쉼표로 구분하여 추출하세요.",
        "다음 광산용어 설명의 핵심어를 최대 5개 출력하세요.",
    ],
    "row_correction": [
        "다음 일일 장비 점검 행의 OCR 오류와 띄어쓰기만 고쳐 JSON으로 출력하세요.",
        "다음 표 행 정보를 원문 구조를 유지한 채 올바르게 정정하세요.",
    ],
    "row_summary": [
        "아래 일일 장비 점검 행을 자연어 한 줄로 요약하세요.",
        "다음 점검 행의 핵심 정보를 한 문장으로 정리하세요.",
    ],
    "row_qa": [
        "다음 일일 장비 점검 행을 보고 질문에 답하세요.",
        "제공된 행 정보만 사용하여 질문에 답하세요.",
    ],
    "row_structuring": [
        "다음 일일 장비 점검 행을 지정된 JSON 형식으로 구조화하세요.",
    ],
    "ocr": [
        "다음 광산현장 OCR 셀을 주변 문맥과 후보를 참고해 보수적으로 교정하세요.",
    ],
}


def normalize_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def compact_text(value: Any) -> str:
    return re.sub(r"\s+", "", normalize_text(value))


def stable_bucket(value: str, modulo: int = 10) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % modulo


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL 파싱 실패 {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_csv_flexible(path: Path) -> list[list[str]]:
    last_error: Exception | None = None
    for encoding in ("cp949", "utf-8-sig", "utf-8"):
        try:
            with path.open("r", encoding=encoding, newline="") as f:
                return [[normalize_text(v) for v in row] for row in csv.reader(f)]
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"CSV 인코딩을 읽지 못했습니다: {path}: {last_error}")


def parse_day(rows: list[list[str]], filename: str) -> str | None:
    joined = " ".join(" ".join(row) for row in rows[:4])
    m = re.search(r"2024\s*년\s*7\s*월\s*(\d{1,2})\s*일", joined)
    if not m:
        m = re.search(r"2407(\d{2})", filename)
    if not m:
        return None
    return f"2024-07-{int(m.group(1)):02d}"


def expected_days() -> list[str]:
    return [f"2024-07-{d:02d}" for d in range(1, 32) if date(2024, 7, d).weekday() != 6]


def split_for_date(day: str, train_dates: set[str], valid_dates: set[str], test_dates: set[str]) -> str:
    if day in test_dates:
        return "test"
    if day in valid_dates:
        return "valid"
    return "train"


def parse_date_list(text: str | None) -> set[str]:
    if not text:
        return set()
    values: set[str] = set()
    for raw in text.split(","):
        raw = raw.strip()
        if not raw:
            continue
        if re.fullmatch(r"\d{1,2}", raw):
            values.add(f"2024-07-{int(raw):02d}")
        elif re.fullmatch(r"2024-07-\d{2}", raw):
            values.add(raw)
        else:
            raise ValueError(f"날짜 형식 오류: {raw}")
    return values


def first_sentence(description: str, max_chars: int = 240) -> str:
    text = normalize_text(description)
    text = re.sub(r"^설명\s*", "", text)
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    parts = re.split(r"(?<=[.!?。])\s+", text, maxsplit=1)
    result = parts[0].strip()
    if len(result) > max_chars:
        result = result[:max_chars].rsplit(" ", 1)[0].strip()
    return result


def extract_keywords(term: str, description: str, limit: int = 5) -> list[str]:
    text = normalize_text(description)
    tokens = re.findall(r"[가-힣]{2,}|[A-Za-z][A-Za-z0-9\-]{1,}", text)
    counts = Counter(t for t in tokens if t not in STOPWORDS and not t.startswith("설명"))
    term_tokens = re.findall(r"[가-힣]{2,}|[A-Za-z][A-Za-z0-9\-]{1,}", term)
    ordered: list[str] = []
    for token in term_tokens:
        if token not in ordered and token not in STOPWORDS:
            ordered.append(token)
    for token, _ in counts.most_common(30):
        if token not in ordered:
            ordered.append(token)
        if len(ordered) >= limit:
            break
    return ordered[:limit]


def corrupt_text(text: str, rng: random.Random, allow_delete: bool = False) -> str:
    clean = normalize_text(text)
    if not clean:
        return clean
    chars = list(clean)
    positions = [i for i, ch in enumerate(chars) if ch in CHAR_CONFUSIONS]
    if positions:
        pos = rng.choice(positions)
        chars[pos] = rng.choice(CHAR_CONFUSIONS[chars[pos]])
    noisy = "".join(chars)
    if len(noisy) >= 4 and rng.random() < 0.75:
        pos = rng.randint(1, len(noisy) - 1)
        noisy = noisy[:pos] + " " + noisy[pos:]
    if allow_delete and len(noisy) >= 6 and rng.random() < 0.20:
        pos = rng.randrange(len(noisy))
        if noisy[pos] not in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz":
            noisy = noisy[:pos] + noisy[pos + 1 :]
    if noisy == clean:
        if " " in clean:
            noisy = clean.replace(" ", "", 1)
        elif len(clean) > 1:
            noisy = clean[:1] + " " + clean[1:]
    return normalize_text(noisy)


def corrupt_row(row: dict[str, str], rng: random.Random) -> dict[str, str]:
    noisy = dict(row)
    # 식별자는 보호하고, 설명/장비명/형식의 띄어쓰기와 한글 오인식만 합성한다.
    if noisy.get("inspection_note"):
        noisy["inspection_note"] = corrupt_text(noisy["inspection_note"], rng, allow_delete=True)
    elif noisy.get("equipment"):
        noisy["equipment"] = corrupt_text(noisy["equipment"], rng)
    if noisy.get("model") and rng.random() < 0.25:
        noisy["model"] = re.sub(r"\s+", "", noisy["model"])
    return noisy


def render_user(instruction: str, input_text: str) -> str:
    return f"[지시]\n{instruction}\n\n[입력]\n{input_text}".strip()


def make_example(
    *,
    task: str,
    instruction: str,
    input_text: str,
    output_text: str,
    split: str,
    source: str,
    group_id: str,
    metadata: dict[str, Any] | None = None,
    system_prompt: str = DOMAIN_SYSTEM,
) -> dict[str, Any]:
    meta = dict(metadata or {})
    meta.update({
        "task": task,
        "source": source,
        "split": split,
        "group_id": group_id,
        "is_synthetic": source in {"dictionary_noise", "row_noise"},
    })
    return {
        "instruction": instruction,
        "input": input_text,
        "output": output_text,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": render_user(instruction, input_text)},
            {"role": "assistant", "content": output_text},
        ],
        "metadata": meta,
    }


def load_terms(path: Path) -> list[dict[str, str]]:
    terms: list[dict[str, str]] = []
    for row in read_jsonl(path):
        term = normalize_text(row.get("term"))
        desc = normalize_text(row.get("description"))
        if term and desc:
            terms.append({"term": term, "description": desc})
    return terms


def build_term_examples(terms: list[dict[str, str]], rng: random.Random) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for item in terms:
        term, desc = item["term"], item["description"]
        split_bucket = stable_bucket(term)
        split = "test" if split_bucket == 0 else "valid" if split_bucket == 1 else "train"
        group_id = f"term:{hashlib.sha1(term.encode('utf-8')).hexdigest()[:16]}"
        one_line = first_sentence(desc)
        keywords = extract_keywords(term, desc)
        if one_line:
            examples.append(make_example(
                task="term_definition",
                instruction=rng.choice(INSTRUCTION_TEMPLATES["term_definition"]),
                input_text=term,
                output_text=one_line,
                split=split,
                source="dictionary_rule",
                group_id=group_id,
                metadata={"term": term},
            ))
            examples.append(make_example(
                task="term_from_definition",
                instruction=rng.choice(INSTRUCTION_TEMPLATES["term_from_definition"]),
                input_text=one_line,
                output_text=term,
                split=split,
                source="dictionary_rule",
                group_id=group_id,
                metadata={"term": term},
            ))
        if keywords:
            examples.append(make_example(
                task="keyword_extraction",
                instruction=rng.choice(INSTRUCTION_TEMPLATES["keyword_extraction"]),
                input_text=desc[:900],
                output_text=", ".join(keywords),
                split=split,
                source="dictionary_rule",
                group_id=group_id,
                metadata={"term": term},
            ))
        # 같은 용어는 같은 split에만 존재하도록 term 단위 그룹을 유지한다.
        for variant_idx in range(2):
            noisy = corrupt_text(term, rng, allow_delete=variant_idx == 1)
            candidates = [noisy, term]
            if variant_idx == 1:
                candidates.append(compact_text(term))
            candidates = list(dict.fromkeys(v for v in candidates if v))
            rng.shuffle(candidates)
            input_text = json.dumps({"ocr_text": noisy, "candidates": candidates}, ensure_ascii=False)
            examples.append(make_example(
                task="term_canonicalization",
                instruction=rng.choice(INSTRUCTION_TEMPLATES["term_canonicalization"]),
                input_text=input_text,
                output_text=term,
                split=split,
                source="dictionary_noise",
                group_id=group_id,
                metadata={"term": term, "variant": variant_idx},
            ))
    return examples


def load_csv_rows(gt_dir: Path) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for path in sorted(gt_dir.glob("*.csv")):
        if "복사본" in path.name:
            continue
        rows = read_csv_flexible(path)
        day = parse_day(rows, path.name)
        if not day:
            continue
        equipment = ""
        for row_index, row in enumerate(rows[3:], start=3):
            values = (row + ["", "", "", ""])[:4]
            if values[0]:
                equipment = values[0]
            model, registration, note = values[1], values[2], values[3]
            note = re.sub(r"\s*\?\s*", " / ", note)
            note = re.sub(r"\s+", " ", note).strip(" / ")
            if not any([equipment, model, registration, note]):
                continue
            if not any([model, registration, note]):
                continue
            output.append({
                "date": day,
                "equipment": equipment,
                "model": model,
                "registration": registration,
                "inspection_note": note,
                "source_csv": path.name,
                "row_index": str(row_index),
            })
    return output


def row_clean_payload(row: dict[str, str]) -> dict[str, str]:
    return {
        "equipment": row.get("equipment", ""),
        "model": row.get("model", ""),
        "registration": row.get("registration", ""),
        "inspection_note": row.get("inspection_note", ""),
    }


def row_summary(row: dict[str, str]) -> str:
    equipment = row.get("equipment") or "장비분류 미기재"
    model = row.get("model") or "형식 미기재"
    registration = row.get("registration") or "등록번호 미기재"
    note = row.get("inspection_note") or "점검내용 미기재"
    return f"{equipment} {model}({registration}): {note}"


def build_row_examples(
    rows: list[dict[str, str]],
    rng: random.Random,
    train_dates: set[str],
    valid_dates: set[str],
    test_dates: set[str],
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row in rows:
        day = row["date"]
        split = split_for_date(day, train_dates, valid_dates, test_dates)
        group_id = f"row:{day}:{row['source_csv']}:{row['row_index']}"
        clean = row_clean_payload(row)
        clean_json = json.dumps(clean, ensure_ascii=False, sort_keys=True)
        noisy = corrupt_row(clean, rng)
        noisy_json = json.dumps(noisy, ensure_ascii=False, sort_keys=True)
        examples.append(make_example(
            task="row_correction",
            instruction=rng.choice(INSTRUCTION_TEMPLATES["row_correction"]),
            input_text=noisy_json,
            output_text=clean_json,
            split=split,
            source="row_noise",
            group_id=group_id,
            metadata={"date": day, "source_csv": row["source_csv"], "row_index": int(row["row_index"])},
        ))
        examples.append(make_example(
            task="row_summary",
            instruction=rng.choice(INSTRUCTION_TEMPLATES["row_summary"]),
            input_text=clean_json,
            output_text=row_summary(row),
            split=split,
            source="real_row_rule",
            group_id=group_id,
            metadata={"date": day, "source_csv": row["source_csv"], "row_index": int(row["row_index"])},
        ))
        examples.append(make_example(
            task="row_structuring",
            instruction=rng.choice(INSTRUCTION_TEMPLATES["row_structuring"]),
            input_text=" | ".join([clean["equipment"], clean["model"], clean["registration"], clean["inspection_note"]]),
            output_text=clean_json,
            split=split,
            source="real_row_rule",
            group_id=group_id,
            metadata={"date": day, "source_csv": row["source_csv"], "row_index": int(row["row_index"])},
        ))
        qa_items: list[tuple[str, str]] = []
        if clean["registration"] and clean["model"]:
            qa_items.append((f"등록번호 {clean['registration']}인 장비의 형식은 무엇입니까?", clean["model"]))
        if clean["model"]:
            qa_items.append((f"{clean['model']} 행의 점검 내용은 무엇입니까?", clean["inspection_note"] or "미기재"))
        if clean["model"] and clean["equipment"]:
            qa_items.append((f"{clean['model']}은 어떤 장비 분류에 속합니까?", clean["equipment"]))
        for q_idx, (question, answer) in enumerate(qa_items):
            qa_input = json.dumps({"row": clean, "question": question}, ensure_ascii=False)
            examples.append(make_example(
                task="row_qa",
                instruction=rng.choice(INSTRUCTION_TEMPLATES["row_qa"]),
                input_text=qa_input,
                output_text=answer,
                split=split,
                source="real_row_rule",
                group_id=group_id,
                metadata={"date": day, "source_csv": row["source_csv"], "row_index": int(row["row_index"]), "qa_index": q_idx},
            ))
    return examples


def page_contexts(records: list[dict[str, Any]]) -> dict[tuple[str, int], list[dict[str, Any]]]:
    by_page: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_page[(str(row.get("document_id", "")), int(row.get("page_index", -1)))].append(row)
    return by_page


def text_for_context(row: dict[str, Any]) -> str:
    return normalize_text(row.get("gt_text") if row.get("reviewed") else row.get("raw_text"))


def protected_tokens(text: str) -> list[str]:
    patterns = [
        r"(?<![A-Za-z0-9가-힣])[A-Z]{1,6}[A-Z0-9()\-]{1,15}(?![A-Za-z0-9가-힣])",
        r"(?<!\d)\d{2,4}[가-힣]\s*\d{3,4}(?!\d)",
        r"(?<!\d)\d{2,4}\s*[가-힣]{1,3}\s*\d{3,4}(?!\d)",
        r"(?<!\d)\d+(?:\.\d+)?(?:시간|대|개|통|종|회|톤|kg|mm|cm|m)?(?!\d)",
    ]
    found: list[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            token = match.group(0).strip()
            if token and token not in found:
                found.append(token)
    return found


def build_ocr_examples(
    annotation_paths: list[Path],
    terms: list[dict[str, str]],
    train_dates: set[str],
    valid_dates: set[str],
    test_dates: set[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in annotation_paths:
        records.extend(read_jsonl(path))
    if not records:
        return []
    by_page = page_contexts(records)
    term_index = [(t["term"], first_sentence(t["description"], 180)) for t in terms]
    examples: list[dict[str, Any]] = []
    fallback_days = expected_days()

    for row in records:
        if not row.get("reviewed"):
            continue
        raw = normalize_text(row.get("raw_text"))
        gt = normalize_text(row.get("gt_text"))
        if not raw and not gt:
            continue
        metadata = row.get("metadata") or {}
        day = normalize_text(metadata.get("gt_day"))
        if not day:
            page_idx = int(row.get("page_index", -1))
            if 0 <= page_idx < len(fallback_days):
                day = fallback_days[page_idx]
        split = split_for_date(day, train_dates, valid_dates, test_dates)
        key = (str(row.get("document_id", "")), int(row.get("page_index", -1)))
        page = by_page.get(key, [])
        target_row = int(row.get("row", -1))
        target_col = int(row.get("col", -1))
        row_ctx = [text_for_context(r) for r in sorted(page, key=lambda r: int(r.get("col", -1))) if int(r.get("row", -2)) == target_row and r is not row]
        col_ctx = [text_for_context(r) for r in sorted(page, key=lambda r: int(r.get("row", -1))) if int(r.get("col", -2)) == target_col and r is not row]
        candidates = [normalize_text(c.get("text")) for c in row.get("candidates", []) if normalize_text(c.get("text"))]
        # 문자열 유사도 기반의 간단한 사전 검색. 학습 데이터 생성 시 외부 모델을 사용하지 않는다.
        query_key = compact_text(raw or gt)
        retrieved: list[dict[str, str]] = []
        scored: list[tuple[float, str, str]] = []
        if query_key:
            q_chars = set(query_key)
            for term, desc in term_index:
                t_key = compact_text(term)
                overlap = len(q_chars & set(t_key)) / max(len(q_chars | set(t_key)), 1)
                if overlap > 0.15:
                    scored.append((overlap, term, desc))
            for score, term, desc in sorted(scored, reverse=True)[:5]:
                retrieved.append({"term": term, "description": desc, "score": round(score, 4)})
        payload = {
            "ocr_text": raw,
            "cell_role": normalize_text(row.get("role")) or "unknown",
            "row_context": [v for v in row_ctx if v][:8],
            "column_context": [v for v in col_ctx if v][:8],
            "gnn_candidates": list(dict.fromkeys(candidates))[:8],
            "retrieved_mining_terms": retrieved,
            "protected_tokens": protected_tokens(raw),
        }
        action = "keep" if raw == gt else "correct"
        task = "ocr_keep" if action == "keep" else "ocr_correct"
        output = json.dumps({"text": gt, "action": action}, ensure_ascii=False)
        group_id = f"cell:{row.get('document_id')}:{row.get('page_index')}:{row.get('row')}:{row.get('col')}"
        examples.append(make_example(
            task=task,
            instruction=INSTRUCTION_TEMPLATES["ocr"][0],
            input_text=json.dumps(payload, ensure_ascii=False),
            output_text=output,
            split=split,
            source="real_ocr_pair",
            group_id=group_id,
            metadata={
                "date": day,
                "document_id": row.get("document_id"),
                "page_index": row.get("page_index"),
                "row": row.get("row"),
                "col": row.get("col"),
                "role": row.get("role"),
                "action": action,
            },
            system_prompt=OCR_SYSTEM,
        ))
    return examples


def deduplicate(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    output: list[dict[str, Any]] = []
    for ex in examples:
        key = hashlib.sha256((ex["instruction"] + "\n" + ex["input"] + "\n" + ex["output"]).encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        output.append(ex)
    return output


def allocate_with_capacity(target: int, weights: dict[str, float], capacities: dict[str, int]) -> dict[str, int]:
    allocation = {task: min(capacities.get(task, 0), int(target * weight)) for task, weight in weights.items()}
    remainder = target - sum(allocation.values())
    tasks = sorted(weights, key=lambda t: weights[t], reverse=True)
    while remainder > 0:
        progressed = False
        for task in tasks:
            if allocation.get(task, 0) < capacities.get(task, 0):
                allocation[task] = allocation.get(task, 0) + 1
                remainder -= 1
                progressed = True
                if remainder == 0:
                    break
        if not progressed:
            break
    return allocation


def sample_split(rows: list[dict[str, Any]], target: int, rng: random.Random) -> list[dict[str, Any]]:
    if target <= 0 or len(rows) <= target:
        rng.shuffle(rows)
        return rows
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[row["metadata"]["task"]].append(row)
    for values in by_task.values():
        rng.shuffle(values)
    capacities = {task: len(values) for task, values in by_task.items()}
    allocation = allocate_with_capacity(target, TASK_WEIGHTS, capacities)
    selected: list[dict[str, Any]] = []
    for task, count in allocation.items():
        selected.extend(by_task.get(task, [])[:count])
    if len(selected) < target:
        used_ids = {id(x) for x in selected}
        remainder = [x for x in rows if id(x) not in used_ids]
        rng.shuffle(remainder)
        selected.extend(remainder[: target - len(selected)])
    rng.shuffle(selected)
    return selected[:target]


def validate_no_group_leak(datasets: dict[str, list[dict[str, Any]]]) -> None:
    groups = {split: {r["metadata"]["group_id"] for r in rows} for split, rows in datasets.items()}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        overlap = groups[a] & groups[b]
        if overlap:
            sample = sorted(overlap)[:5]
            raise RuntimeError(f"split group leakage {a}/{b}: {sample}")


def write_report(out_dir: Path, datasets: dict[str, list[dict[str, Any]]], manifest: dict[str, Any]) -> None:
    lines = ["# 규칙 기반 광산 지시 데이터셋 샘플", "", f"총 샘플: **{manifest['total_count']:,}개**", ""]
    for split in ("train", "valid", "test"):
        lines.append(f"## {split}")
        task_counts = Counter(r["metadata"]["task"] for r in datasets[split])
        lines.append("")
        lines.append("- " + ", ".join(f"{k}: {v}" for k, v in sorted(task_counts.items())))
        lines.append("")
        shown: Counter[str] = Counter()
        for row in datasets[split]:
            task = row["metadata"]["task"]
            if shown[task] >= 1:
                continue
            shown[task] += 1
            lines.extend([
                f"### {task}",
                f"- 지시: {row['instruction']}",
                f"- 입력: `{row['input'][:500]}`",
                f"- 출력: `{row['output'][:500]}`",
                "",
            ])
    (out_dir / "samples.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="24년 7월 GT와 광산용어 사전으로 규칙 기반 EXAONE 지시 데이터셋을 생성합니다.")
    parser.add_argument("annotations", nargs="*", help="GT가 결합된 annotation JSONL. 생략하면 용어/행 지시 데이터만 생성")
    parser.add_argument("--gt-dir", default="data/gt/real", help="240701.csv 등이 있는 폴더")
    parser.add_argument("--terms", default="data/domain/mine_terms_with_desc.jsonl", help="광산용어 JSONL")
    parser.add_argument("--output-dir", default="workspace/instruction_dataset")
    parser.add_argument("--target-count", type=int, default=4851, help="전체 지시 데이터 수. 0이면 전체 저장")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid-dates", default=None, help="예: 25,26,27 또는 2024-07-25,...")
    parser.add_argument("--test-dates", default=None, help="예: 29,30,31 또는 2024-07-29,...")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    gt_dir = Path(args.gt_dir).expanduser().resolve()
    terms_path = Path(args.terms).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    annotation_paths = [Path(p).expanduser().resolve() for p in args.annotations]

    if not gt_dir.is_dir():
        raise NotADirectoryError(gt_dir)
    if not terms_path.exists():
        raise FileNotFoundError(terms_path)
    for path in annotation_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    csv_rows = load_csv_rows(gt_dir)
    all_dates = sorted({r["date"] for r in csv_rows})
    valid_dates = parse_date_list(args.valid_dates)
    test_dates = parse_date_list(args.test_dates)
    if not valid_dates and not test_dates:
        if len(all_dates) < 8:
            raise SystemExit("날짜가 너무 적습니다. --valid-dates와 --test-dates를 지정하십시오.")
        test_dates = set(all_dates[-3:])
        valid_dates = set(all_dates[-6:-3])
    if valid_dates & test_dates:
        raise SystemExit("valid/test 날짜가 중복됩니다.")
    train_dates = set(all_dates) - valid_dates - test_dates

    terms = load_terms(terms_path)
    pool: list[dict[str, Any]] = []
    pool.extend(build_term_examples(terms, rng))
    pool.extend(build_row_examples(csv_rows, rng, train_dates, valid_dates, test_dates))
    pool.extend(build_ocr_examples(annotation_paths, terms, train_dates, valid_dates, test_dates))
    pool = deduplicate(pool)

    pools = {split: [r for r in pool if r["metadata"]["split"] == split] for split in ("train", "valid", "test")}
    if args.target_count > 0:
        train_target = int(args.target_count * 0.80)
        valid_target = int(args.target_count * 0.10)
        test_target = args.target_count - train_target - valid_target
        targets = {"train": train_target, "valid": valid_target, "test": test_target}
    else:
        targets = {k: 0 for k in pools}

    datasets = {split: sample_split(list(rows), targets[split], rng) for split, rows in pools.items()}
    validate_no_group_leak(datasets)

    out_dir.mkdir(parents=True, exist_ok=True)
    ocr_dir = out_dir / "ocr_alignment"
    for split, rows in datasets.items():
        write_jsonl(out_dir / f"{split}.jsonl", rows)
        # 발표자료와 동일한 Instruction-Input-Output 전용 파일도 별도로 저장한다.
        iio_rows = [{
            "instruction": r["instruction"],
            "input": r["input"],
            "output": r["output"],
            "metadata": r["metadata"],
        } for r in rows]
        write_jsonl(out_dir / f"{split}.instruction.jsonl", iio_rows)
        # 2단계 OCR 정렬 학습용: 실제 OCR/GT 셀 쌍만 별도 저장한다.
        ocr_rows = [r for r in rows if r["metadata"]["task"] in {"ocr_correct", "ocr_keep"}]
        write_jsonl(ocr_dir / f"{split}.jsonl", ocr_rows)

    counts_by_split = {split: len(rows) for split, rows in datasets.items()}
    counts_by_task = {split: dict(Counter(r["metadata"]["task"] for r in rows)) for split, rows in datasets.items()}
    counts_by_source = {split: dict(Counter(r["metadata"]["source"] for r in rows)) for split, rows in datasets.items()}
    manifest = {
        "version": 1,
        "seed": args.seed,
        "target_count": args.target_count,
        "total_count": sum(counts_by_split.values()),
        "counts": counts_by_split,
        "counts_by_task": counts_by_task,
        "counts_by_source": counts_by_source,
        "pool_counts": {split: len(rows) for split, rows in pools.items()},
        "terms": len(terms),
        "csv_rows": len(csv_rows),
        "annotation_files": [str(p) for p in annotation_paths],
        "train_dates": sorted(train_dates),
        "valid_dates": sorted(valid_dates),
        "test_dates": sorted(test_dates),
        "split_policy": "GT/row samples split by date; dictionary samples split by stable term hash; no group_id overlap.",
        "training_plan": {
            "stage1": "train/valid/test.jsonl 전체를 이용한 도메인 지시 튜닝",
            "stage2": "ocr_alignment/train/valid/test.jsonl을 이용해 낮은 학습률로 OCR 교정 정렬",
        },
        "ocr_alignment_counts": {
            split: sum(r["metadata"]["task"] in {"ocr_correct", "ocr_keep"} for r in rows)
            for split, rows in datasets.items()
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out_dir, datasets, manifest)

    print(f"terms        : {len(terms):,}")
    print(f"GT rows      : {len(csv_rows):,}")
    print(f"pool         : {len(pool):,}")
    print(f"train dates  : {sorted(train_dates)}")
    print(f"valid dates  : {sorted(valid_dates)}")
    print(f"test dates   : {sorted(test_dates)}")
    for split in ("train", "valid", "test"):
        print(f"{split:5s}: {len(datasets[split]):,} / pool {len(pools[split]):,}")
        print("  tasks:", counts_by_task[split])
    print(f"output       : {out_dir}")
    print("다음: samples.md와 manifest.json을 검수한 뒤 stage1 지시 튜닝을 실행하십시오.")


if __name__ == "__main__":
    main()
