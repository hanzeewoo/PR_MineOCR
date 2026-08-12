# 빠른 실행 순서 — 현재 경로 반영본

프로젝트와 기본 입력 PDF 경로는 이미 다음 값으로 설정되어 있습니다.

```text
프로젝트: /home/hansh4381/바탕화면/__PR_MineOCR_GNNLLM/mining_doc_ai_v3
기본 PDF: /home/hansh4381/바탕화면/__PR_MineOCR_GNNLLM/mining_doc_ai_v3/data/raw/24년 7월 일일장비 점검현황.pdf
```

## 1. 프로젝트 이동 및 가상환경 활성화

```bash
cd "/home/hansh4381/바탕화면/__PR_MineOCR_GNNLLM/mining_doc_ai_v3"
source "/home/hansh4381/venvs/proj/bin/.venv/.venv/bin/activate"
```

## 2. 패키지 설치

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-core.txt
```

## 3. 환경 파일 생성

```bash
cp -n .env.example .env
```

`.env`에 새 CLOVA URL과 Secret만 입력합니다. 프로젝트 경로와 EXAONE 기본 모델은 이미 반영되어 있습니다.

## 4. 환경 검사

```bash
python scripts/00_check_environment.py
```

## 5. 기본 PDF 데이터 생성

입력 경로를 생략하면 `config/default.yaml`의 기본 PDF를 자동 사용합니다.

```bash
python scripts/01_bootstrap_dataset.py
```

## 6. 라벨링

```bash
ANN=$(find workspace/annotations -name "*.jsonl" | head -1)
streamlit run scripts/annotation_app.py -- --annotations "$ANN"
```

## 7. GNN 학습

```bash
python scripts/02_build_graph_dataset.py "$ANN"
python scripts/03_train_gnn.py workspace/graphs/dataset_manifest.json
```

## 8. EXAONE 데이터 생성 및 학습

```bash
python scripts/04_prepare_llm_dataset.py "$ANN"
python scripts/05_train_exaone_qlora.py workspace/llm_dataset
```

## 9. 최종 실행

```bash
python scripts/07_run_pipeline.py
```

## 스캐너 자동 감시

```bash
python scripts/08_watch_scan_folder.py
```
