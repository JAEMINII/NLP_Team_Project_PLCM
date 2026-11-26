# NLP_Team_Project_PLCM

비정형데이터분석 수업의 한국어 뉴스 AI 생성 탐지 팀 프로젝트입니다.

**주제: 사람이 쓴 한국어 뉴스 기사 중 일부 줄을 LLM이 다시 썼을 때, 어느 줄이 AI가 쓴 줄인지 찾아낼 수 있는가?**

## 팀 자료

- [Google Drive 프로젝트 폴더](https://drive.google.com/drive/folders/1SoxMtWy9KBAVrUR7IgLFanO5ptqPDx7B?hl=ko) — 데이터 CSV는 저장소에 올리지 않고 드라이브에서 공유합니다(AI-Hub 데이터 재배포 제한, 파일 크기).
- [Notion](https://app.notion.com/p/40c4d5cb8a4380be9dcceb612f4c80f0?source=copy_link) — 회의록·일정
- [미리캔버스 발표 자료](https://www.miricanvas.com/v2/ko/design2/32b0ba0f-cdb5-4175-ac44-95feee51f573?location=design&type=copy_link&access=link&permission=editor)
- [Team Proposal](docs/team_proposal.md) · [원본 Word 파일](docs/team_proposal.docx) — 초기 제안서(기사 전체 단위 탐지)

## 일정

| 날짜 | 할 일 |
|---|---|
| **11/16(월)** | 데이터 수집 완료, train/validation/test 분할 배포, 성민·세용 역할 확정 |
| **11/20(금)** | 각자 맡은 모델 결과 확인, 가능하면 피규어까지 제작 → **16시 원격 회의** |

## 1. 주제를 바꾼 이유

처음에는 기사 **전체**가 사람 글인지 AI 글인지 구분하는 과제였습니다. AI-Hub 신문기사 원문과 LEDE의 AI 생성 기사로 문자 2~4-gram 탐지기를 만들었더니 AUROC 0.9996이 나와 한 학기 과제로는 너무 쉬웠습니다. 이전 실험 코드와 결과는 [네 전략 실험 안내](data_processed/demo_guide_ko.md), [IB 실험 안내](data_processed/ib_ngram/README.md)에 남겨 두었습니다.

그래서 문제를 **기사 일부 줄만 AI가 고친 경우, 고친 줄을 찾는 줄 단위 탐지**로 바꿨습니다. 같은 방식(문자 2~4-gram TF-IDF + 선형 분류기)을 새 데이터 일부(민서 담당 2,000건)에 적용하면 **AI 줄 F1이 0.56 정도**로, 이전보다 훨씬 어려운 과제임을 확인했습니다.

## 2. 데이터 생성 과정

> 수집·전처리·클리닝·생성·검수 전체 파이프라인과 해결한 문제는 [Dataset.md](Dataset.md)에 정리했습니다.

### 원문

- AI-Hub 「문서요약 텍스트」 신문기사 원문에서 전처리 후 **10줄 이상**인 기사를 골랐습니다.
- 기자 이름, 사진 설명·출처, 지역 표시, 부제 등 본문이 아닌 줄을 뺀 학습용 본문(`clean_body`)을 만들고, 원문(`source_text`)은 따로 보관했습니다.
- 이전 실험(파일럿 400건, 시험 1,000건 등)에 쓴 기사 2,403건은 제외했습니다.

### 다섯 가지 유형 (각 2,000건, 총 10,000건)

| 유형 | 내용 | 줄 라벨 |
|---|---|---|
| `human` | 원문 그대로 | 모든 줄 0 |
| `front` | 앞부분 연속 3줄을 AI가 재작성 | 재작성 3줄만 1 |
| `middle` | 중간의 연속 3줄을 AI가 재작성 | 재작성 3줄만 1 |
| `end` | 끝부분 연속 3줄을 AI가 재작성 | 재작성 3줄만 1 |
| `full` | 전체를 AI가 재작성 | 모든 줄 1 |

- 생성 방식은 **원문 재작성**입니다. 원문을 보여주고 지정한 줄을 사실·수치·직접인용을 유지한 채 다시 쓰게 했습니다(프롬프트 `rewrite_partial_v8` / `rewrite_full_v8`).
- 분할은 기사 단위로 **train 7,000 / validation 1,500 / test 1,500**이며, 유형과 생성 모델 비율이 분할마다 같습니다. 같은 기사가 두 유형에 들어가지 않습니다.
- 줄 단위로는 약 15만 줄이고, 그중 AI 줄은 약 32%입니다.

### 생성 분담

한 사람당 2,500건(human 500 + AI 생성 2,000)을 맡았습니다.

| 담당 | 생성 모델 | AI 생성 건수 |
|---|---|---:|
| 성민 | Gemini (`gemini-4-argon-medium`) | 1,000 |
| 재민 (성민 몫 재배정) | Claude Opus 5.5 (medium) | 500 |
| 재민 (성민 몫 재배정) | Astra 6 (medium) | 500 |
| 세용 | GPT-6 Luna (`gpt-6-luna`) | 2,000 |
| 재민 | GPT-6 Sol (`gpt-6-sol`, medium) | 2,000 |
| 민서 | Claude Sonnet 5.5 (`claude-sonnet-5-5`) | 2,000 |

성민 몫 중 1,000건은 Gemini 사용량 한도 때문에 Opus와 Astra로 나눴습니다. 기사·유형·분할은 원래 배정 그대로이고, 두 모델 모두 train 350 / validation 75 / test 75건입니다.

### 검수와 교체

1. 각자 생성 후 자동 검수(`plcm_v8_qc.py`): 줄 수, 직접인용 보존, 숫자, 원문과의 유사도, 앞뒤 문맥 유입 등을 확인합니다.
2. 꼭 필요한 행만 재생성하고, 여러 번 재생성해도 안 되면 그 기사를 **같은 유형·분할·분야·길이(가능하면 같은 줄 수)의 예비 기사로 교체**합니다.
3. 교체 이력은 review2~review14 교체 로그로 남겼습니다(누적 778건).

### 현재 상황 (11/17 기준)

- **10,000건 생성·검수 완료.** 최종 파일은 드라이브 `DATASET` 폴더의 `plcm_v8_all.csv`와 분할별 `plcm_v8_train.csv` / `plcm_v8_validation.csv` / `plcm_v8_test.csv`입니다.
- 한 행이 기사 하나이고, `text`(줄바꿈으로 구분한 본문)와 `line_labels`(줄별 0/1)로 바로 줄 단위 학습에 쓸 수 있습니다. 컬럼 설명은 [Dataset.md](Dataset.md) 7.1절에 있습니다.

## 3. 모델 실험

> 팀원 네 명의 기존 실험 종합은 [Experiments.md](Experiments.md)에 있습니다. 세용의 최신 결과는 [11월 26일 팀 공통 채점기의 T1·T2 재채점](experiments/seyong/protocol_regrade_20261126/README.md)에서 확인할 수 있습니다.

세용의 [전체 데이터 Y1–Y3와 Week 12 추가 실험](experiments/seyong/README.md)은 `seyong` 브랜치에 보관합니다. 최신 재채점 폴더에는 T1·T2 점수 배열 8개, 비교표, 공통 채점 코드, 독립 검증과 팀 기준 실행 재현 기록을 담았습니다. 기존 실험과 최신 재채점의 평가 조건도 함께 설명합니다.

모든 모델은 **같은 분할, 같은 평가 지표**로 비교합니다. 판정 기준값(threshold)과 하이퍼파라미터는 validation에서만 정하고, test는 마지막에 한 번만 씁니다. 주 지표는 **줄 단위 AI F1**이며, 위치별(초반/중간/끝/전체)·생성 모델별 결과도 함께 봅니다.

### 수업 내용 활용 — 성민, 세용

활용할 방법: BOW, N-gram, TF-IDF, Perplexity, KNN, 확률 모형(나이브 베이즈), LSA, t-SNE, FastText·Doc2Vec, feature selection metrics

**추천 분배** (11/16에 담당 확정)

| 담당 | 내용 | 산출물 |
|---|---|---|
| 1. 문서 분류 + shortcut 점검 | TF-IDF → χ²/IG 피처 선택 → NB/SGD, 상위 피처를 보며 형식적 흔적이 있는지 확인 | 문서·문장 단위 분류 점수, artifact 보고서 |
| 2. 확률 LM + PPL | n-gram LM 학습, 문장 PPL, 기사 내부 대비 PPL 차이, 사람/AI 로그비 | 문장별 PPL 피처 |
| 3. LSA 문맥 + 문체 피처 | LSA 이웃 문장 유사도, KNN, 띄어쓰기·쉼표·품사 다양성 같은 한국어 문체 피처(KatFish 방식) | 문장별 문맥·문체 피처 |
| 4. 통합 + 평가 | 공통 전처리 파이프라인, stacking, span 묶기, 평가 지표와 bootstrap | 최종 모델, 결과표 |

### 최신 모델 — 재민, 민서

수업 초반 장표에 나온 사전학습 언어 모델 중 몇 개를 맡아 같은 데이터로 학습·평가하고, 수업 방법과 비교합니다.

### 모델 후보 (쉬운 것부터)

먼저 **기준선**을 확인합니다. front·end 재작성 구간은 항상 첫 3줄·마지막 3줄이라 줄 위치만 써도 점수가 나올 수 있으므로, 위치만 쓰는 분류기와 "전부 AI / 전부 사람" 예측 점수를 넘는지 봅니다.

**1단계: 수업 방법**

| 모델 | 입력 | 특징 |
|---|---|---|
| 문자 2~4-gram TF-IDF + 로지스틱 회귀 / 선형 SVM | 줄 하나 | AI 줄 F1 약 0.56을 확인한 출발점 |
| TF-IDF + 나이브 베이즈, χ²·IG 피처 선택 | 줄 하나 | 상위 피처로 어떤 표현이 AI 신호인지 해석 |
| n-gram 언어모델 + 퍼플렉서티(PPL) | 줄 + 같은 기사 다른 줄 | 사람 기사로 학습한 LM에서 기사 평균 대비 PPL이 튀는 줄을 찾음 |
| LSA + KNN, 이웃 줄 유사도 | 줄 + 앞뒤 줄 | AI 줄은 앞뒤 사람 줄과 문체가 이어지지 않는다는 가정 |
| FastText / Doc2Vec + 분류기 | 줄 하나 | 임베딩 기반 비교군 |
| 위 피처를 합친 스태킹 + 구간 묶기 | 기사 전체 | 부분 재작성은 항상 연속 3줄이라 줄별 점수를 구간으로 정리 |

**2단계: 사전학습 인코더 미세조정**

| 모델 | 비고 |
|---|---|
| KLUE-RoBERTa (base → large) | 한국어 뉴스·위키로 학습, 첫 주력 후보 |
| KLUE-BERT base | 일반 BERT 비교군 |
| KoELECTRA / KcELECTRA | 학습이 가벼움. KcELECTRA는 댓글체 학습이라 뉴스와의 차이 비교용 |
| XLM-RoBERTa, mDeBERTa-v3 | 다국어 모델, 한국어 전용 모델과 비교 |

입력은 두 방식을 비교합니다: (1) `[앞줄] [대상 줄] [뒷줄]`로 대상 줄 하나 판정, (2) 기사 전체를 넣고 토큰 분류 후 줄 단위로 평균(512토큰 초과 기사는 잘라야 함).

**3단계: LLM 기반**

| 방법 | 내용 |
|---|---|
| 퍼플렉서티 기반 제로샷 탐지 (Fast-DetectGPT, Binoculars 방식) | 한국어 LLM(예: Kanana)으로 줄별 확률 곡률·PPL 비율 계산. 학습 없이 1단계 n-gram PPL과 비교 |
| 한국어 LLM + LoRA 분류 미세조정 | 가장 무겁지만 가장 강할 가능성이 큼. GPU 여유가 있을 때 마지막에 시도 |

평가에서는 줄 단위 AI F1과 함께 **middle 성능**(위치로는 맞힐 수 없는 유형)과 **생성 모델 하나를 빼고 학습해 그 모델로만 평가**(leave-one-generator-out)한 결과를 따로 봅니다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `docs/` | 제안서 |
| `data_processed/` | 이전(기사 전체 단위) 실험 결과와 안내 |
| `prepare_lede_aihub.py`, `run_ib_ngram.py`, `demo_strategy_baseline.py`, `audit_unseen_generator.py` | 이전 실험 코드 |

데이터 CSV는 [팀 자료 폴더](https://drive.google.com/drive/folders/1SoxMtWy9KBAVrUR7IgLFanO5ptqPDx7B?hl=ko)에서 받습니다.
