<div align="center">

# ⛏️🌷 MineOCR v3

### 광산 현장 문서 GNN + EXAONE OCR 교정 시스템

**OCR은 읽고, GNN은 표 구조를 보고, EXAONE은 필요한 곳만 고칩니다.**

<br>

![CLOVA OCR](https://img.shields.io/badge/CLOVA_OCR-V2-FFA4A4?style=for-the-badge&labelColor=FCF9EA)
![GNN](https://img.shields.io/badge/GNN-GATv2-BADFDB?style=for-the-badge&labelColor=FCF9EA)
![EXAONE](https://img.shields.io/badge/LLM-EXAONE_3.5-FFBDBD?style=for-the-badge&labelColor=FCF9EA)

<br>

**₊˚⊹♡ OCR, but a little more careful. ♡⊹˚₊**

<sub>Layout-aware · Domain-aware · Conservative correction</sub>

<br><br>

`scan`　→　`OCR`　→　`graph`　→　`correction`　→　`document`

</div>

---

## ୨୧ 한눈에 보기

MineOCR은 광산 현장의 **점검표 · 작업일지 · 운행일보처럼 표 구조가 강한 문서**를 대상으로 하는 OCR 후처리 파이프라인입니다.

CLOVA OCR 결과를 바로 정답으로 쓰지 않습니다.  
표의 행·열 관계를 GNN으로 보고, 후보만으로 판단하기 어려운 셀만 EXAONE으로 넘겨 **보수적으로 교정**합니다.

|  | 역할 | 하는 일 |
|:--:|---|---|
| 🧾 | **CLOVA OCR V2** | 스캔/PDF에서 1차 텍스트와 좌표 추출 |
| 🕸️ | **Layout Graph + GNN** | 셀 간 관계를 보고 OCR 후보 선택 · 오류 판정 |
| 🌸 | **EXAONE 3.5** | GNN이 `__LLM__`으로 넘긴 셀만 문맥 기반 교정 |
| 🎀 | **Output Layer** | Excel · JSON · 감사 로그 · 검색 가능한 PDF 생성 |

> [!NOTE]
> **MineOCR의 작은 원칙 (｡•̀ᴗ-)✧**  
> 차량번호, 장비 모델명, 수량처럼 한 글자 차이가 중요한 값은  
> **“그럴듯하게 고치기”보다 “함부로 바꾸지 않기”**를 우선합니다.

---

## 🧭 Pipeline · 𐙚˙⋆.˚

```mermaid
flowchart LR
    A["🗂️ 스캔 / PDF"] --> B["🧾 CLOVA OCR V2"]
    B --> C["🧩 표 셀 · 레이아웃 그래프"]
    C --> D["🕸️ GNN<br/>후보 선택 + 오류 판정"]

    D -->|"후보 확정"| F["🌷 최종 셀 텍스트"]
    D -->|"__LLM__"| E["🌸 EXAONE 3.5<br/>광산 문맥 기반 교정"]
    E --> F

    F --> G["🎀 Excel · JSON<br/>Audit Log · Searchable PDF"]

    classDef cream fill:#FCF9EA,stroke:#D8D0AA,color:#303030,stroke-width:1px;
    classDef mint fill:#BADFDB,stroke:#82BDB7,color:#213B39,stroke-width:1px;
    classDef coral fill:#FFA4A4,stroke:#E87C7C,color:#3D2323,stroke-width:1px;
    classDef pink fill:#FFBDBD,stroke:#E99696,color:#402828,stroke-width:1px;

    class A,B cream;
    class C,D mint;
    class E pink;
    class F,G coral;
```

### 왜 GNN + EXAONE인가요? ૮₍ ˶ᵔ ᵕ ᵔ˶ ₎ა

GNN은 새로운 문자열을 직접 만들어내지 않습니다.

셀의 위치, 주변 행·열, OCR confidence와 후보들을 함께 보고 **가장 적절한 후보를 선택**합니다. 후보군 안에서 답을 고르기 어렵다면 억지로 선택하지 않고 `__LLM__`으로 넘깁니다.

EXAONE은 그렇게 전달된 셀만 받아 같은 행·열의 문맥, 광산 용어사전, 변경 금지 식별자를 참고해 교정합니다.

```text
🕸️ GNN  = 어디를 고칠지 + 어떤 후보가 맞는지 판단
🌸 LLM  = 후보만으로 해결되지 않는 셀을 제한적으로 교정
```

---

## 💗 지금 가지고 있는 데이터

### 🗒️ `24년 7월 일일장비 점검현황.pdf`

- 이미지 기반 **27페이지**
- 동일한 형식의 주 표 반복
- 페이지별 주 표가 약 **28행 × 6열** 구조로 안정적으로 검출

### 📚 `mine_terms_with_desc.jsonl`

광산 용어 **751개**를 사용합니다.

```json
{
  "term": "...",
  "description": "...",
  "initial": "...",
  "page": "..."
}
```

> [!IMPORTANT]
> **정답은 모델이 만들지 않습니다. ＿〆(。。)**  
> 원시 PDF와 용어사전만으로 지도학습 GNN이나 OCR 교정 LLM의 정답을 만들지 않습니다.  
> 실제 셀 이미지를 사람이 확인한 `gt_text`가 학습 기준입니다.

CLOVA 결과는 **정답이 아니라 annotation 초안**으로만 사용합니다.

---

## 🧺 Repository

<details open>
<summary><b>프로젝트 구조 보기 · ˚₊‧꒰ა ♡ ໒꒱ ‧₊˚</b></summary>

```text
mining_doc_ai_v3/
│
├── config/
│   └── default.yaml                 # 전체 설정
│
├── mining_ai/
│   ├── clova.py                     # CLOVA V2 호출 · 캐시 · 파싱
│   ├── layout.py                    # PDF 렌더링 · 기울기 보정 · 표/셀 검출
│   ├── terms.py                     # 광산 용어 검색 · OCR 후보 생성
│   ├── graph.py                     # 노드/엣지/후보 텐서 생성
│   ├── gnn_model.py                 # GATv2 기반 후보 선택 모델
│   ├── llm.py                       # EXAONE 프롬프트 · 추론 · 보호 규칙
│   ├── pipeline.py                  # 전체 순차 파이프라인
│   └── outputs.py                   # Excel · JSON · PDF · 감사 로그
│
├── scripts/
│   ├── 00_check_environment.py      # 환경 진단
│   ├── 01_bootstrap_dataset.py      # OCR + annotation 초안
│   ├── annotation_app.py            # 전문가 셀 라벨링 UI
│   ├── 02_build_graph_dataset.py    # PyG 그래프 데이터 생성
│   ├── 03_train_gnn.py              # GNN 학습
│   ├── 04_prepare_llm_dataset.py    # 실제 + 합성 EXAONE 데이터 생성
│   ├── 05_train_exaone_qlora.py     # EXAONE QLoRA 파인튜닝
│   ├── 06_merge_exaone_lora.py      # LoRA 병합 (선택)
│   ├── 07_run_pipeline.py           # 단일 문서 처리
│   ├── 08_watch_scan_folder.py      # 스캔 폴더 감시
│   └── 09_evaluate_ablation.py      # CER · WER 비교
│
└── workspace/
```

</details>

---

# 01 · 🧁 Setup

> **준비부터 차근차근 ୧(๑•̀ᗝ•́)૭**

## CUDA 확인

GPU 학습을 시작하기 전에 CUDA 상태를 확인합니다.

```bash
nvidia-smi

python - <<'PY'
import torch

print("torch          :", torch.__version__)
print("compiled CUDA  :", torch.version.cuda)
print("CUDA available :", torch.cuda.is_available())
PY
```

`torch.cuda.is_available()`이 `True`인지 확인합니다.

EXAONE QLoRA 학습은 CUDA가 정상인 환경을 기준으로 합니다.

### 📦 패키지 설치

```bash
cd /home/hansh4381/바탕화면/__PR_MineOCR_GNNLLM/mining_doc_ai_v3

python -m pip install -U pip

# PyTorch는 현재 CUDA 환경에 맞는 wheel을 먼저 설치
python -m pip install -r requirements-gpu.txt
```

PyTorch Geometric 설치가 실패하면 현재 `torch / CUDA` 조합에 맞는 PyG 설치 방법을 사용합니다.

---

# 02 · 🔐 Environment

`.env.example`을 복사합니다.

```bash
cp .env.example .env
nano .env
```

```dotenv
CLOVA_OCR_INVOKE_URL=https://.../general
CLOVA_OCR_SECRET=새로_발급한_Secret

MINING_AI_PROJECT_ROOT=/home/hansh4381/바탕화면/__PR_MineOCR_GNNLLM/mining_doc_ai_v3

EXAONE_BASE_MODEL=LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct

HF_TOKEN=
```

### 🔑 Key & Model

- CLOVA Invoke URL과 Secret은 `.env`에만 저장
- `.env`는 Git에 커밋하지 않기
- 외부에 노출된 Secret은 폐기 후 새로 발급
- 로컬 EXAONE은 별도의 “EXAONE API Key”가 필요하지 않음
- Hugging Face 인증이 필요한 경우에만 `HF_TOKEN` 사용
- 모델을 이미 내려받았다면 `EXAONE_BASE_MODEL`에 로컬 폴더 지정 가능

환경 확인:

```bash
python scripts/00_check_environment.py
```

---

# 03 · ✏️ Annotation

## ① OCR + 셀 크롭 생성

```bash
python scripts/01_bootstrap_dataset.py
```

생성되는 작업 폴더:

```text
workspace/
├── pages/
├── normalized/
├── crops/
├── cache/
│   └── clova/
└── annotations/
    └── <document-id>.jsonl
```

페이지 이미지는 SHA-256 기준으로 캐시합니다.  
이미 처리한 이미지라면 CLOVA를 다시 호출하지 않습니다.

## ② 전문가 정답 입력

```bash
ANN=$(ls workspace/annotations/*.jsonl | head -1)

streamlit run scripts/annotation_app.py \
  -- \
  --annotations "$ANN"
```

셀 이미지를 직접 보면서 `gt_text`를 입력합니다.

### 📝 라벨링 원칙

1. CLOVA가 맞으면 **원문을 그대로 정답 처리**
2. 실제 빈칸이면 **정답도 빈칸**
3. 차량번호 · 장비 모델명 · 수량은 **추측 금지**
4. 검증/시험 데이터에는 자동 교정 결과를 정답으로 사용하지 않기

> [!TIP]
> **애매한 숫자는 억지로 귀엽게(?) 고치지 않습니다 ( • ̀ω•́ )✧**  
> 숫자와 식별자는 “비슷해 보이는 값”으로 복원하는 것보다  
> 확실하지 않으면 유지하거나 사람이 확인할 수 있게 남기는 편이 낫습니다.

---

# 04 · 🕸️ GNN

## Graph Dataset

```bash
python scripts/02_build_graph_dataset.py "$ANN"
```

표의 각 셀을 하나의 노드로 보고 주변 셀과 연결해 그래프를 만듭니다.

### 🫧 Node features

```text
CLOVA 셀 텍스트 임베딩
정규화된 좌표 x1, y1, x2, y2
셀 폭 · 높이 · 중심 좌표
CLOVA confidence
문자열 길이
한글 · 숫자 · 영문 · 공백 · 기호 비율
빈 셀 여부
```

### 🪢 Edge features

```text
좌 / 우 인접
상 / 하 인접
같은 행 · 같은 열의 2-hop 관계
relative dx / dy
거리
수평 · 수직 overlap
노드 간 OCR confidence 차이
```

## 🎯 Candidate selection

GNN은 아래 후보 중 하나를 선택합니다.

```text
CLOVA 원문
띄어쓰기 후보
OCR 혼동 후보
광산 용어 후보
반복 서식 후보
빈칸
__LLM__
```

정답이 후보군에 없으면 임의의 문자열을 만들지 않고 `__LLM__`을 선택하도록 학습합니다.

### 🏋️ Train

```bash
python scripts/03_train_gnn.py \
  workspace/graphs/dataset_manifest.json
```

결과:

```text
models/gnn/
├── layout_candidate_gnn.pt
├── layout_candidate_gnn.history.csv
└── layout_candidate_gnn.test_metrics.json
```

현재처럼 문서가 하나뿐인 초기 단계에서는 페이지 단위 분할을 사용할 수 있습니다.

다만 성능을 제대로 증명하려면 다른 월, 작성자, 문서 종류, 스캔 조건의 자료를 **독립 시험 세트**로 두는 편이 좋습니다.

---

# 05 · 🌸 EXAONE

> **필요한 셀만 조심조심 · (｡•̀ᴗ-)✧**

## Dataset

```bash
python scripts/04_prepare_llm_dataset.py "$ANN"
```

EXAONE 학습 데이터에는 다음 정보가 들어갑니다.

- 전문가가 직접 교정한 실제 OCR pair
- CLOVA가 이미 맞는 `keep` 예제
- 광산 표준 용어에서 만든 보조 합성 OCR 오류
- 같은 행 / 같은 열 문맥
- GNN 후보
- 용어사전 검색 결과와 짧은 설명
- 변경 금지 식별자

용어사전의 `description` 전체를 정답 출력으로 학습하지 않습니다.

설명은 **검색 문맥**으로만 사용하고, 교정 정답은 가능한 한 원래 셀 형식을 유지합니다.

## 🎀 QLoRA

```bash
python scripts/05_train_exaone_qlora.py \
  workspace/llm_dataset \
  --epochs 3 \
  --batch-size 1 \
  --grad-accum 16
```

| Setting | Value |
|---|---|
| 🌱 Base model | EXAONE 3.5 2.4B Instruct |
| 🧊 Quantization | 4-bit NF4 QLoRA |
| 🎗️ LoRA rank | 32 |
| 🎗️ LoRA alpha | 64 |
| 🏆 Best checkpoint | validation loss 기준 |

프롬프트 토큰은 loss에서 제외하고 **assistant의 교정 결과만 학습**합니다.

결과:

```text
models/llm/
└── exaone35-mining-ocr-lora/
```

LoRA 병합은 선택 사항입니다.

```bash
python scripts/06_merge_exaone_lora.py
```

```text
models/llm/
└── exaone35-mining-ocr-merged/
```

---

# 06 · 🚀 Run

> **준비됐으면 출발! ٩(ˊᗜˋ*)و**

학습된 모델로 실제 문서를 처리합니다.

```bash
python scripts/07_run_pipeline.py
```

결과:

```text
data/CompleteDoc/<파일명_시간>/
│
├── *_final.xlsx
├── *_final.json
├── *_audit.csv
├── *_searchable.pdf
├── run_summary.json
│
├── normalized/
└── crops/
```

### 🔎 Searchable PDF

한국어 검색 가능한 PDF를 만들려면 시스템에 한국어 폰트가 필요합니다.

자동으로 찾지 못할 경우 `.env`에 직접 지정합니다.

```dotenv
KOREAN_FONT_PATH=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
```

---

# 07 · 👀 Watch Folder

스캐너 저장 폴더를 `data/ScanDoc`으로 두고 다음 스크립트를 실행합니다.

```bash
python scripts/08_watch_scan_folder.py
```

파일 복사가 끝나기 전에 처리하지 않도록 **파일 크기가 안정된 새 문서만** 읽습니다.

처리 이력:

```text
workspace/watch_state.json
```

---

# 08 · 📊 Evaluation

> **좋아졌는지는 숫자로 확인하기 · ＿〆(。。)**

독립 시험 문서에도 같은 방식으로 전문가 정답 annotation을 만든 뒤 비교합니다.

```bash
python scripts/09_evaluate_ablation.py \
  workspace/annotations/test-document.jsonl \
  data/CompleteDoc/.../test-document_final.json
```

### 📐 비교 지표

| Metric | CLOVA | + GNN | + EXAONE |
|:--|:--:|:--:|:--:|
| CER | ✓ | ✓ | ✓ |
| WER | ✓ | ✓ | ✓ |
| Cell exact match | ✓ | ✓ | ✓ |
| 숫자/식별자 exact match | ✓ | ✓ | ✓ |

최종 CER과 CLOVA CER 차이에 대해서는 **paired bootstrap 95% interval**도 계산합니다.

> [!CAUTION]
> 비교 구간이 `0`을 포함하면 **“CLOVA보다 우수하다”**고 단정하지 않습니다.

가능하면 전체 평균만 남기지 않고 아래 조건별 결과도 함께 기록합니다.

```text
작성자
문서 서식
스캔 품질
문서 종류
```

---

# 09 · 🌱 More Data

현재 27페이지는 파이프라인 검증과 초기 모델을 만드는 데는 사용할 수 있지만,  
서식·작성자·스캔 조건에 대한 일반화까지 주장하기에는 부족합니다.

추가 데이터는 단순히 페이지 수만 늘리기보다 **조건을 다양하게 만드는 쪽**을 우선합니다.

- 🗓️ 다른 월/날짜의 일일 장비 점검현황
- ✍️ 작성자가 다른 필체
- ✏️ 연필 · 볼펜 · 희미한 복사본
- 📑 점검일지 · 작업일지 · 운행일보 · 폐수배출 운영일지
- ↗️ 셀 경계를 넘는 필기
- 🫧 인접 셀과 겹친 필기
- ⚖️ 오류가 없는 셀 / 오류가 있는 셀의 균형

`min_real_llm_pairs_warning=500`은 학습 성공을 보장하는 숫자가 아닙니다.

최종 데이터 규모는 독립 시험 세트의 **CER/WER 성능 곡선이 어느 시점에서 포화되는지** 보고 결정합니다.

---

# 10 · 🔐 Security & License

## 🔑 CLOVA

```text
Invoke URL  → .env
Secret      → .env
```

둘 다 저장소에 커밋하지 않습니다.  
노출된 Secret은 재사용하지 않습니다.

## 📜 EXAONE

EXAONE 모델은 연구/검증과 실제 제품 배포에서 필요한 권한이 다를 수 있습니다.  
상용화 전에 사용하는 모델 버전의 공식 라이선스를 다시 확인합니다.

## 🪪 Document Privacy

현장 문서에는 작성자 정보, 차량번호 등 민감한 값이 포함될 수 있습니다.

실제 운영에서는 아래 항목을 별도로 정합니다.

```text
학습 데이터 보관 기간
원본 문서 접근 권한
로그 보관 정책
외부 반출 정책
개인정보 마스킹 정책
```

---

# 11 · 🫶 Rules

<div align="center">

### ₊˚⊹♡ MineOCR의 교정 원칙 ♡⊹˚₊

</div>

이 프로젝트는 정확도를 높인다는 이유로 모델이 문서를 마음대로 다시 쓰는 방향을 택하지 않습니다.

### 🙅 하지 않는 것

- 원시 OCR 결과를 자동 정답으로 사용하기
- GNN이 문자열을 생성한다고 가정하기
- 용어사전 설명을 그대로 OCR 출력으로 만들기
- 모델명 · 차량번호 · 수량을 LLM이 자유롭게 바꾸게 두기
- 모델을 학습하지 않은 상태에서 “CLOVA보다 정확하다”고 주장하기

### 🌷 지향하는 것

```text
확실하면 수정하고,
애매하면 넘기고,
식별자는 최대한 보존하고,
모든 변경은 기록한다.
```

<div align="center">

**૮₍ ˶ᵔ ᵕ ᵔ˶ ₎ა**

</div>

---

<div align="center">

### 🎨 Palette

![Cream](https://img.shields.io/badge/%23FCF9EA-Cream-FCF9EA?style=flat-square&labelColor=FCF9EA)
![Mint](https://img.shields.io/badge/%23BADFDB-Mint-BADFDB?style=flat-square&labelColor=BADFDB)
![Coral](https://img.shields.io/badge/%23FFA4A4-Coral-FFA4A4?style=flat-square&labelColor=FFA4A4)
![Pink](https://img.shields.io/badge/%23FFBDBD-Pink-FFBDBD?style=flat-square&labelColor=FFBDBD)

<br><br>

### ⛏️🌷 MineOCR v3

**Layout-aware · Domain-aware · Conservative correction**

₊˚⊹♡  
**OCR, but a little more careful.**  
♡⊹˚₊

<sub>made for messy documents from the field · (｡•̀ᴗ-)✧</sub>

</div>
