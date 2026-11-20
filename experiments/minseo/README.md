# 민서 실험: KoELECTRA · KoGPT2 · 수업 확률모형 · 문체 피처

줄 단위 AI 탐지(주 지표: 줄 단위 AI F1)에서 사전학습 모델 두 개(KoELECTRA, KoGPT2)를 단독으로, 그리고 수업에서 배운
확률모형·문체 피처와 묶어서 평가한다. 데이터, 분할, 기준값 규칙, 지표는 `experiments/jaemin`과 같아서 KLUE-RoBERTa
결과(test F1 0.792, 후처리 없음)와 바로 비교할 수 있다.

## 실험 기록

| 차수 | 날짜 | 문서 | 요약 |
|---|---|---|---|
| 1차 | 2026-11-20 | [1차_실험_설계_결과.md](1차_실험_설계_결과.md) | ELECTRA 문맥 있음 test F1 0.767. 성능 대부분을 ELECTRA가 내고, 옆 줄 AI 말투(연속 구조)에 기대는 것을 줄 섞기로 확인 |

## 실험

| 구분 | 실험 | 쓰는 신호 |
|---|---|---|
| 단독 | ELECTRA | KoELECTRA-small 파인튜닝 점수 (대상 줄 + 앞뒤 줄) |
| 단독 | GPT-2 | KoGPT2 조건부 PPL과 토큰 확률 통계 |
| 단독 | n-gram LM | 사람용·AI용 형태소 3-gram LM의 PPL과 로그비 |
| 단독 | 문체 피처 | 품사 비율, 품사쌍, 쉼표·띄어쓰기 등 |
| 단독 | 형용사·부사 | train χ² 상위 단어 목록 vs GPT가 말한 목록 |
| 조합 1 | n-gram LM + ELECTRA | stacking |
| 조합 2 | 문체 피처 + GPT-2 | stacking |
| 조합 3 | ELECTRA + GPT-2 | stacking |
| 문맥 | 문맥 있음 / 없음 / 줄 섞기 | ELECTRA, GPT-2, 조합 3 |

정하고 간 것:
- 줄 라벨 전이 확률(HMM 등)은 쓰지 않는다. AI 구간이 연속 3줄인 것은 데이터 설계 규칙이라서다. 같은 이유로 3줄 가중 점수도 뺐다.
- 숫자 피처는 원래 값과 함께 "기사 평균 대비 차이"(그 줄 값 - 같은 기사 나머지 줄 평균)도 쓴다.
- 줄 섞기: 학습한 모델은 그대로 두고 test 기사의 줄 순서만 섞는다. 앞뒤 줄이 같은 기사의 아무 줄이 되므로, 순서와 흐름에 기대는 정도를 잰다.

## 학습과 평가 규칙

- ELECTRA는 train으로 학습한다. 원문과 글자까지 같은 AI 줄은 학습에서만 뺀다.
- 피처 모델(GPT-2, n-gram, 문체, 형용사·부사)과 조합은 **validation으로 학습**한다. ELECTRA는 train 줄을 이미 봐서 train 점수를 쓸 수 없기 때문에, 모든 모델을 같은 조건으로 맞췄다.
- validation 기사 5-fold로 out-of-fold 점수를 만들어 기준값을 고르고(1~99% 분위수 197개 중 F1 최고), validation 전체로 다시 학습해 test에 한 번 적용한다.
- 분류기는 표준화 + 로지스틱 회귀.

## 파일

| 파일 | 환경 | 내용 |
|---|---|---|
| `common.py` | | 데이터 로드, 줄 표, 기사 평균 대비 차이, 줄 섞기, Kiwi 캐시, 기준값, 지표 |
| `01_koelectra.py` | GPU | 파인튜닝 (`--context 1`, `--context 0`), 줄 섞기 test 점수 |
| `02_kogpt2_ppl.py` | GPU | 줄 / 조건부 / 줄 섞기 PPL 피처 (validation, test) |
| `03_style_features.py` | CPU | 문체 피처 |
| `04_adj_adv.py` | CPU | 형용사·부사 χ²·log-odds, GPT 목록 비교 (`results/adj_adv_lists.md`) |
| `05_ngram_lm.py` | CPU | Kneser-Ney 형태소 3-gram LM |
| `06_stack_eval.py` | CPU | 전체 평가, `results/all_results.md` |
| `gpt_selfreport_words.txt` | | GPT에게 받은 형용사·부사 (직접 채움) |
| `run_colab.ipynb` | | Colab에서 clone 후 전체 실행 |

## 실행

Colab T4에서 `run_colab.ipynb`를 위에서부터 실행한다(약 1~1.5시간 예상). 데이터 CSV는 재민 실험과 같은 Drive 파일을
내려받고, 중간 산출물은 `PLCM_OUT`(기본: Drive의 `PLCM_runs/minseo`)에 저장한다. 단계별로 따로 돌려도 되고, 06은
아직 없는 입력을 건너뛰고 나머지로 표를 만든다.
