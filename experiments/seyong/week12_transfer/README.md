# Week 12 실습 응용: AI 재작성 단어사전과 지도학습

이 문서는 최초 v1 비교를 보존한다. [11월 23일 자체 T1 재평가](../../../other_experiments/seyong/protocol_v2/README.md)에 이어, [11월 26일 팀 공통 채점기의 T1·T2 재채점](../protocol_regrade_20261126/README.md)을 별도 실행·결과로 기록했다. 최신 줄 비교에는 후자의 raw 결과를 사용한다.

세용 Y1–Y3의 **추가 실험**이다. 제공된 Week 12 실습은 영어 호텔 리뷰의 긍정/부정을 예측한다. PLCM에는 감성 정답이나 별점이 없으므로, 그 결과나 영어 감성사전을 AI 여부로 오인해 쓰지 않았다. 대신 실습의 **말뭉치 기반 단어사전**, **Multinomial NB**, **로지스틱 회귀**, **1~2gram 비교**를 PLCM의 사람(0)/AI 개입(1) 정답에 맞게 다시 학습했다. 문서 과제와 줄 과제를 분리했다.

## 수업 수식과 이 실험의 연결

1. **말뭉치 사전 (Week 12 Notebook 1, §3; PDF p.10):** 단어 (w)가 있는 train 기사와 없는 train 기사의 평균 AI 정답 (ar y_w,\bar y_{\neg w})를 비교했다. 실습의 Welch 통계량을 이진 정답에 적용했다.

   $$
   T_w=\frac{\bar y_w-\bar y_{\neg w}}{\sqrt{s_w^2/n_w+s_{\neg w}^2/n_{\neg w}}}.
   $$

   `min_df=20`, 양측 (p<0.05) 또는 (p<0.001)로 단어를 고른 뒤, 기사에 등장한 **고유한** AI 단어 수에서 사람 단어 수를 뺐다. 식의 출처는 실습이지만 여기서 (y)는 별점이 아니라 AI 개입 여부다. 여러 단어를 동시에 시험하므로 단어별 (p)값은 탐색적 단서이며 인과적·보편적 AI 표현의 증거가 아니다.

2. **학습된 단어 가중치 (Notebook 2, §1):** 로지스틱 회귀의 점수는 (z_d=b+\sum_j\beta_j x_{dj})이고, (x_{dj})는 형태소 1gram 또는 1~2gram 횟수다. 실습처럼 NB와 로지스틱 회귀를 비교했다. 학습된 가중치는 감성 점수가 아니라 사람/AI 정답과의 연관성이다. 기사 (1+\log) TF나 TF-IDF가 아닌 **횟수 CountVectorizer**를 사용했다.

3. **평가:** `Macro-F1=(F1_human+F1_AI)/2`와 AUROC, 사람 오탐률을 함께 기록했다. 모든 후보, 단어사전·벡터화·모델은 train에서만 학습했다. 임계값과 후보 선택은 validation Macro-F1, 이어서 AUROC로 결정한 뒤 test를 계산했다.

## 데이터·설정

- 원래 조립본 10,000기사 및 공유 분할: train 7,000 / validation 1,500 / test 1,500. Test의 사람/AI 수는 300/1,200이다.
- 기존에 저장된 Okt 형태소 토큰을 **원문 해시로 검증해 재사용**했다. 모든 품사·문장부호를 유지했다. 기사 본문 토큰만 입력하고 생성 모델명, 담당자, 품질 상태, 변형 유형, 마스크 위치를 피처로 쓰지 않았다.
- 품질 상태 `review_needed`를 포함한 기존 행을 유지했다. 줄 과제는 원래 0-based 줄 번호를 사용하고 `unchanged_ai_line_indices` 1,862줄을 제외해 총 151,625줄을 사용했다. Test는 22,718줄이다.
- 사전: train 문서의 단어별 Welch 통계량, `min_df=20`, 두 사전 컷오프 0.05/0.001. 분류 점수는 고유 AI 단어 수 − 고유 사람 단어 수이며 임계값은 validation에서 선택했다.
- NB: 문서 형태소 unigram CountVectorizer `min_df=2`, `alpha=1`.
- 문서 로지스틱 회귀: unigram / unigram+bigram × 기본 / `class_weight=balanced`, `C=1`, `liblinear`. 4개를 사전에 정하고 validation에서 선택했다.
- 줄 로지스틱 회귀: unigram / unigram+bigram, `min_df=5`, 최대 200,000피처, `class_weight=balanced`, `C=1`. 두 후보를 validation에서 선택했다.
- 영어 Hu–Liu/SentiWordNet 사전, 별점 Elastic Net 회귀, 긍정·부정 seed 단어 전파는 **사용하지 않았다**. 한국어 기사에 영어 호텔 감성 단어를 그대로 적용할 근거가 없고, PLCM에는 별점·감성 정답도 없다.

## Test 결과

### 문서 단위: 사람 vs AI 개입

| 방법 | Validation Macro-F1 | Test Macro-F1 | Test AUROC | Test 사람 오탐률 |
|---|---:|---:|---:|---:|
| 항상 AI | — | 0.4444 | 0.5000 | 100.0% |
| Week 12 단어사전, `alpha=0.001` | 0.5839 | 0.5715 | **0.6598** | 65.3% |
| Week 12 Multinomial NB | 0.5279 | 0.5114 | 0.5365 | 60.7% |
| Week 12 로지스틱, 1~2gram·균형 가중치 | **0.5855** | **0.5791** | 0.6469 | 71.7% |
| 기존 Y2 FastText 평균 + KNN | 0.5285 | 0.5117 | 0.5117 | 81.0% |

로지스틱 회귀는 validation Macro-F1로 선택했다. 단어사전의 Test AUROC가 더 높지만 이를 보고 선택 모델을 바꾸지 않았다. 두 새 방법 모두 기존 Y2보다 분리는 나아졌으나, **사람 기사 오탐은 여전히 매우 높다**. Test 로지스틱은 사람 300건 중 215건을 AI로 오탐했다. 기존 Y2와 동일한 데이터·분할의 참고 비교지만, 이 실험은 AI 정답으로 단어 가중치를 학습하므로 학습 조건이 다르다.

### 줄 단위: 재작성된 줄 찾기

| 방법 | Validation Macro-F1 | Test Macro-F1 | Test AI F1 | Test AUROC | Test 사람 줄 오탐률 | Test AI 줄 재현율 |
|---|---:|---:|---:|---:|---:|---:|
| 기존 Y1 PPL | 0.4683 | 0.4677 | 0.2515 | 0.4501 | 30.7% | 24.4% |
| Week 12 로지스틱, 1~2gram | **0.6528** | **0.6559** | **0.5232** | **0.7207** | 21.2% | 52.5% |

줄 모델은 Test AI 줄 6,954개 중 3,649개를 찾고, 사람 줄 15,764개 중 3,347개를 오탐했다. 기존 PPL 대비 개선됐지만, 약 절반의 AI 줄을 놓치고 사람 줄의 약 5분의 1을 오탐한다. 유형별 결과는 [`line_test_by_variant.csv`](results/line_test_by_variant.csv)에 있다.

![기존 Y1/Y2와 Week 12 추가 실험의 Test 비교](results/week12_vs_y1_y2_test.png)

## 해석 범위

- 이것은 **감성 분석 성능**이 아니라 Week 12의 단어 통계·지도학습 절차를 **AI 개입 탐지에 전이한 결과**다. 이 보고서의 숫자를 실습 노트북의 호텔 리뷰 성능과 직접 비교하지 않는다.
- 단어 예시는 연관성 분석이다. 뉴스 주제나 생성 과정의 특징이 섞일 수 있으며, 단어 하나만으로 AI 글이라고 단정하지 않는다. `source_category`는 같은 Test에서 유형마다 분포가 같지만 세부 주제 혼입 가능성은 남는다.
- `gpt-6-luna` 기사도 기존 train에 포함돼 있어 **처음 보는 생성 모델 평가가 아니다**. 모델별 진단표는 [`document_test_diagnostics.csv`](results/document_test_diagnostics.csv)에 있으며 모델명·품질 상태는 평가 그룹에만 사용했다.
- 이 추가 실험은 완료된 Y1–Y3 v1과 같은 분할·품질·줄 제외 정책을 따른다. 재민의 공통 프로토콜 **초안**과 다른 평가 규칙을 소급해 충족했다고 표시하지 않는다. 기존 Test는 이미 Y1–Y3 실행 및 파일럿에서 일부 확인됐으므로, 추가 방법의 일반화 주장은 새 독립 평가 자료가 있을 때 더 강하다.

## 파일과 재현

- [`results/document_validation_grid.csv`](results/document_validation_grid.csv): 모든 사전 컷오프와 문서 후보의 validation 점수.
- [`results/document_test_comparison.csv`](results/document_test_comparison.csv), [`results/line_test_comparison.csv`](results/line_test_comparison.csv): 선택을 고정한 뒤 평가한 Test.
- [`results/document_test_scores.csv`](results/document_test_scores.csv): **기사 본문 없는** 문서 Test 점수·정답·판정. 22,718줄의 상세 `line_test_scores.csv`는 로컬 전체 결과에만 저장하고 Git의 대량 줄 예측 제외 규칙에 따라 공개본에서 제외했다.
- [`results/lexicon_word_examples.csv`](results/lexicon_word_examples.csv), [`results/logistic_word_examples.csv`](results/logistic_word_examples.csv): 발표용 단어 예시. 오해를 피하기 위해 관련성이 있다는 뜻으로만 해석한다.
- [`results/verification.json`](results/verification.json): **로컬 전체 결과를 대상으로** 원래 Test ID와 줄 정답 대조, 10개 지표 행 독립 재계산, validation 선택 확인, 임계값 탐색 30개 사례 확인 결과. 공개본에 없는 상세 줄 예측을 재생성하면 검증기를 다시 실행할 수 있다.

Python 환경은 기존 Y1–Y3와 동일하게 준비한다. 원본 CSV와 완료된 Okt 캐시는 별도 데이터 폴더에 있어야 한다. 저장소 루트에서:

```powershell
python experiments/seyong/week12_transfer/run_week12_transfer.py --data-dir "C:\path\plcm_v8_full\data" --reference-dir "C:\path\Downloads" --stage all
python experiments/seyong/week12_transfer/verify_week12_transfer.py --data-dir "C:\path\plcm_v8_full\data"
python experiments/seyong/week12_transfer/postprocess_week12.py --data-dir "C:\path\plcm_v8_full\data"
```

재실행에는 `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`이 필요하다. 원래 기사 CSV, SQLite 토큰 캐시, 본문은 Git에 올리지 않는다. `results/protocol.json`에는 제공된 세 실습 파일의 SHA-256과 고정 설정을 기록했다.
