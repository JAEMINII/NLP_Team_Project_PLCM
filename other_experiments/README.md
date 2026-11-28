# 보고서에 넣지 않은 실험

탐색 단계의 실험, 최종 실행으로 대체된 이전 버전, 보고서 범위 밖의 분석입니다. 파일은 정리 전 위치에서 옮기기만 했고 내용은 바꾸지 않았습니다. 그래서 상대 경로가 옛 위치를 가리키는 코드가 있습니다.

## jaemin

| 파일 | 내용 | 보고서에 넣지 않은 이유 |
|---|---|---|
| `runs/`, `klue_roberta_analysis.*`, `klue_roberta_report.json`, `klue_roberta_test_scores.npy`, `analyze_klue_errors.py` | 1차 KLUE-RoBERTa 실행과 오류 분석 (Colab) | `experiments/jaemin/runs_final/`의 최종 실행으로 대체 |
| `overnight_runs.ipynb`, `postprocess_runs.ipynb`, `postprocess_line_scores.py`, `evaluation_and_postprocess.md` | 1차 실행의 후처리(HMM 등) | 후처리는 `experiments/jaemin/evaluate_run.py`에 통합 |
| `scatter_eval.py`, `scatter_eval.ipynb` | 첫 연속·흩어진 배치 실험 | `build_layout_sets.py`의 T2 세트로 대체 |

## minseo

| 파일 | 내용 | 보고서에 넣지 않은 이유 |
|---|---|---|
| `trial1_261102.ipynb` | 초기 문서 단위 실험 Colab 노트북 | 같은 코드가 `experiments/minseo/초기 실험.py`에 있음 |
| `04_adj_adv.py`, `gpt_selfreport_words.txt` | 형용사·부사 χ²·log-odds, GPT가 스스로 말한 AI 티 단어 목록과 비교 | 언어 분석은 7.4절(재민) 방식으로 보고 |
| `06_stack_eval.py` | 1·2차 결과의 스태킹 결합과 전체 평가 | 결합 실험은 보고서 범위 밖 |
| `07_gpt2_llr.py` | 사람용·AI용 KoGPT2를 따로 미세조정한 로그 비 (AUROC 0.779, `experiments/minseo/1,2차 실험 결과.md`) | 보고서 표 F에는 학습 없는 KoGPT2 퍼플렉서티만 보고 |
| `TODO_최종프로토콜.md` | 최종 실험 전 할 일 목록 | 작업 메모 |

## seongmin

| 파일 | 내용 | 보고서에 넣지 않은 이유 |
|---|---|---|
| `S_seongmin.ipynb` | 문서 단위(사람 vs AI 개입 기사) 나이브 베이즈와 피처 선택 | 보고서 5장은 줄 단위 결과만 보고 |

## seyong

| 파일 | 내용 | 보고서에 넣지 않은 이유 |
|---|---|---|
| `protocol_v2/`, `PLCM_runs/` | 11월 23일 자체 T1 재평가 | 11월 26일 팀 공통 채점기 재채점(`experiments/seyong/protocol_regrade_20261126/`)으로 대체 |

`experiments/seyong/y1_y2_y3_v1/`에는 보고서에 쓴 bigram 퍼플렉서티(Y1) 외에 FastText·Doc2Vec·TF-IDF+LSA 임베딩 KNN(Y2, validation AUROC 0.528)과 t-SNE 시각화(Y3)도 들어 있습니다. 한 실행 묶음이라 나누지 않았습니다.
