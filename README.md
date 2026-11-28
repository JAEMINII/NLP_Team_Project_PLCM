# 어느 줄을 LLM이 고쳐 썼는가: 한국어 뉴스 기사의 줄 단위 AI 재작성 탐지

Team 9 (PLCM) · 문성민, 박세용, 임재민, 최민서 · 한양대학교 비정형데이터분석 2026년 2학기

사람이 쓴 한국어 뉴스 기사의 일부 줄을 LLM이 사실은 유지한 채 고쳐 썼을 때, 어느 줄이 고쳐졌는지 찾는 줄 단위 탐지 프로젝트입니다. 데이터셋 PLCM v8(10,000편, 153,487줄, 3개 제공사의 6개 생성 모델)을 직접 구축했고, 고전적 텍스트 분석 기법부터 사전학습 인코더까지 비교했습니다.

## 최종 제출물

- [최종 보고서 (PDF)](final/Unstructured_Analysis_Team9_Final_Report.pdf)
- [발표 자료 (PDF)](final/NLP_final_presentation_Team9.pdf)

## 주요 결과 (test, AI 줄 F1)

| 방법 | F1 | 비고 |
|---|---|---|
| 고전 최고 (문자 2~4-gram TF-IDF + 로지스틱 회귀) | 0.559 | AUROC 0.730 |
| 학습 없는 LLM 점수 (Qwen2.5-1.5B 퍼플렉서티, Binoculars) | — | AUROC 0.49–0.53 |
| KLUE-RoBERTa-base, 대상 줄만 | 0.682 | |
| KLUE-RoBERTa-base, 기사 전체 (시드 3개) | 0.861 ± 0.005 | |
| KLUE-RoBERTa-large, 새 헤드 (시드 2개) | 0.887 ± 0.001 | 중간 줄 F1 0.743 |
| 최종 앙상블 | 0.894 | 중간 줄 F1 0.755, 흩어진 배치 0.512 |
| 최종 앙상블 + HMM | **0.910** | AUROC 0.978, 사람 기사 오탐률 2.7%, 흩어진 배치 0.253 |

기준값은 모두 validation에서 고르고 test에는 그대로 적용했습니다. 모델과 설정 선택에도 test는 쓰지 않았습니다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `final/` | 최종 보고서와 발표 자료 (PDF) |
| `experiments/` | 보고서에 들어간 실험의 코드와 결과 (팀원별 폴더) |
| `other_experiments/` | 보고서에 넣지 않은 탐색 실험과 이전 버전 ([목록](other_experiments/README.md)) |
| `docs/Dataset.md` | 데이터 수집·전처리·생성·검수 과정 |
| `docs/Protocol.md` | 2차 실험·평가 규칙 (배치 통제 세트 T2, 증강 데이터 D1·D2, 공통 지표) |
| `docs/Experiments.md` | 팀원별 1차 실험 종합 (중간 기록) |
| `docs/figures/` | 발표·보고서 그림과 그림 생성 코드 (`make_dataset_figures.py`, `make_results_figures.py`) |
| `docs/team_proposal.*` | 초기 제안서 (문서 단위 탐지) |
| `docs/report_en/` | 영문 보고서 초안과 생성 코드 (`python make_report.py`). 최종본은 `final/`의 PDF |

데이터 CSV(기사 본문 포함)는 AI-Hub 재배포 제한 때문에 저장소에 올리지 않았습니다. 팀 [Google Drive](https://drive.google.com/drive/folders/1SoxMtWy9KBAVrUR7IgLFanO5ptqPDx7B?hl=ko)에서 공유합니다. 저장소에는 줄별 점수(`*_scores.npy`, CSV 줄 순서), 지표(`metrics.json`)와 집계표만 있습니다.

## 보고서 절과 코드·결과 대응

| 보고서 | 내용 | 코드 | 결과 |
|---|---|---|---|
| 1.1 | 문서 단위 탐지 (AI-Hub vs LEDE, 전략별 AUROC, 길이만 쓴 기준선) | `experiments/document_level/` (`prepare_lede_aihub.py`, `demo_strategy_baseline.py`, `run_ib_ngram.py`) | `experiments/document_level/data_processed/` |
| 1.1 | 형식·길이 통제 후 문체 피처 16개 (AUROC 0.80) | `experiments/minseo/초기 실험.py` | `experiments/minseo/초기 실험.md` 6절 |
| 3 | 데이터셋 구축 | — | `docs/Dataset.md` |
| 4 | 평가 규칙, 공통 채점기 (F1, AUROC, 기준값, HMM) | `experiments/jaemin/evaluate_run.py` | `docs/Protocol.md` |
| 5.1–5.2, 5.4–5.5 | 표현·단위 비교, DF/IG/χ² 피처 선택, 나이브 베이즈 (표 D, E, G) | `experiments/seongmin/S_line_seongmin.ipynb`, `S_test_seongmin.py`, `00_preprocess.py` | `experiments/seongmin/결과요약_줄단위.md`, `results/`, `PLCM_runs/` |
| 5.5 | 구조를 쓰지 않은 줄별 판정 | `experiments/seongmin/S_line_free.ipynb` | 노트북 출력 |
| 5.3 (표 F) | 문체 피처, n-gram 언어모델 로그 비, KoGPT2 퍼플렉서티 | `experiments/minseo/03_style_features.py`, `05_ngram_lm.py`, `02_kogpt2_ppl.py` | `experiments/minseo/1,2차 실험 결과.md`, `results/1차/` |
| 5.3 (표 F) | 형태소 n-gram + 로지스틱 회귀, bigram 퍼플렉서티 | `experiments/seyong/week12_transfer/`, `experiments/seyong/y1_y2_y3_v1/src/` | `experiments/seyong/protocol_regrade_20261126/` (팀 공통 채점기로 재채점) |
| 5.6 | AI 줄과 사람 줄을 가르는 형태소 (표 H) | `experiments/seongmin/S_line_seongmin.ipynb` | `experiments/seongmin/결과요약.md` |
| 6.1 | 학습 없는 방법 (Qwen2.5 퍼플렉서티, Binoculars) | `experiments/jaemin/zeroshot_scores.py` | `experiments/jaemin/runs_final/zeroshot_qwen2.5-1.5b_*` |
| 6.2–6.3 | KLUE-RoBERTa 줄 입력·입력 범위 (표 J) | `experiments/jaemin/klue_roberta_line_v2.py`, `final_experiments_kaggle.ipynb` | `experiments/jaemin/runs_final/klue-roberta_{line,prev2,ctx1,ctx2}_*` |
| 6.2–6.3 | KLUE-RoBERTa 기사 입력 | `experiments/jaemin/klue_roberta_article.py` | `experiments/jaemin/runs_final/klue-roberta_article_*` |
| 6.2–6.3 | KoELECTRA-small, Kanana-2 1.3B + LoRA (표 I) | `experiments/minseo/08_final_protocol.py`, `09_collect_results.py` | `experiments/minseo/최종 실험 결과.md`, `results/3차/` |
| 6.3 | 줄 모델 + 기사 모델 결합 | `experiments/jaemin/final_analysis.py fusion` | `experiments/jaemin/runs_final/fusion_line_article/` |
| 7.1 | 배치 통제 세트 T2, HMM 비교 (표 K) | `experiments/jaemin/build_layout_sets.py`, `evaluate_run.py` | `experiments/jaemin/runs_final/results/summary.md` |
| 7.2 | 배치 증강 D1·D2 (표 L) | `experiments/jaemin/build_layout_sets.py` (D1), `build_train_d2.py` (D2) | `experiments/jaemin/runs_final/results/summary.md` |
| 7.3 | 처음 보는 생성 모델 제공사 | `experiments/jaemin/final_analysis.py holdout` | `experiments/jaemin/runs_final/results/holdout.md` |
| 7.4 | AI 줄을 드러내는 표현 (표 M) | `experiments/jaemin/final_analysis.py language` | `experiments/jaemin/runs_final/results/language.md` |
| 7.5 | 단서만 쓰는 모델, 입력 제거 실험 (표 N) | `experiments/jaemin/final_analysis.py feature_model`, `perturb_build`, `perturb_eval` | `experiments/jaemin/runs_final/results/features.md`, `results/large/perturb_s1.md` |
| 7.6 | 원문 유사도별 재현율 | `experiments/jaemin/final_analysis.py editdist` | `experiments/jaemin/runs_final/results/editdist.md` |
| 7.6 | 새 헤드 (표 O), large 모델 | `experiments/jaemin/klue_roberta_article.py --head ctx`, `ctxhead_kaggle.ipynb`, `large_final_kaggle.ipynb` | `experiments/jaemin/runs_final/results/ctxhead/summary.md`, `results/large/summary.md` |
| 7.6 | 최종 앙상블 | `experiments/jaemin/ensemble_select.py`, `ensemble_runs.py` | `experiments/jaemin/runs_final/ensemble_final/` |

표 F의 "문자 n-gram TF-IDF + 로지스틱 회귀"(재민)는 초기 Colab 실행이라 코드가 저장소에 없습니다. 수치는 `docs/Experiments.md`에 기록되어 있습니다.

## 재현 방법

1. 팀 드라이브에서 `plcm_v8_{train,validation,test}.csv`와 `layout/plcm_v8_layout_{validation,test}.csv`를 받아 한 폴더(`DATA_DIR`)에 둡니다.
2. 모델을 학습해 실행 폴더에 줄별 점수를 저장합니다. 사전학습 모델은 Kaggle T4 GPU 2장에서 학습했고, 실행 순서는 각 노트북(`experiments/jaemin/*_kaggle.ipynb`)에 있습니다.
3. 공통 채점기로 지표를 계산합니다.
   ```
   python experiments/jaemin/evaluate_run.py RUN_DIR DATA_DIR
   ```
4. 집계표는 `python experiments/jaemin/final_analysis.py summary RUNS OUT`으로 만듭니다.

필요한 패키지는 numpy, scikit-learn, torch, transformers, konlpy(Okt, Java 필요)입니다. 팀원별 세부 실행 방법은 각 폴더의 README에 있습니다.

## 역할

| 팀원 | 데이터 생성 | 실험 |
|---|---|---|
| 문성민 | Gemini | 나이브 베이즈와 피처 선택 (5장) |
| 박세용 | GPT-6 Luna | 퍼플렉서티, 로지스틱 회귀, 임베딩 실험 (5장) |
| 임재민 | GPT-6 Sol, Astra, Claude Opus | KLUE-RoBERTa, 배치 통제·증강, 분석, 새 헤드와 최종 모델 (6–7장), 평가 규칙 |
| 최민서 | Claude Sonnet | 초기 문서 단위 실험, 문체 피처·KoGPT2·n-gram LM (5장), KoELECTRA·Kanana (6장) |

## 브랜치

정리 전 각 브랜치(`jaemin`, `minseo`, `seongmin`, `seyong`)는 그대로 남아 있고, 정리 직전 상태는 `pre-cleanup-*` 태그로 표시했습니다.
