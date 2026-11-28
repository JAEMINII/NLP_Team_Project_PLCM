# 세용 팀 공통 채점기 재채점

2026년 11월 26일, 제공된 `Protocol (2).md`를 확인하고 팀의 최신 공통 채점기를 적용한 결과다. 기존 D0·시드 `20261119`의 두 줄 모델을 **T1과 팀 공유 T2에서 평가**했다. 채점기는 [jaemin `99eaeb4`의 evaluate_run.py](https://github.com/JAEMINII/NLP_Team_Project_PLCM/blob/99eaeb4/experiments/jaemin/evaluate_run.py)를 수정 없이 사용했다.

## 주 비교 결과

아래는 **후처리 없는 raw 결과**다. T1 validation의 197개 분위수 후보에서 AI 줄 F1로 고른 기준값을 T1 test와 T2에 고정했다.

| 방법 | T1 test AI 줄 F1 | AUROC | Human 기사 줄 오탐률 | T2 contig3 F1 | T2 scatter3 F1 | contig3 − scatter3 |
|---|---:|---:|---:|---:|---:|---:|
| 형태소 1~2gram 로지스틱 회귀 | 0.5431 | 0.7085 | 38.01% | 0.4337 | 0.4331 | 0.0006 |
| 사람 bigram PPL | 0.4786 | 0.4579 | 99.17% | 0.3278 | 0.3304 | −0.0026 |

- [최종 팀 공통 비교표](최종_팀공통_비교표.csv)
- [유형별 F1과 경계 지표](유형별_경계지표.csv)
- [HMM 보조 결과](HMM_보조결과.csv): 공통 코드가 계산한 후처리는 주 표와 분리한다. PPL의 `-NLL`은 보정된 AI log-odds가 아니므로 PPL+HMM은 특히 참고로만 해석한다.
- [실험별 적용 범위](채점_적용범위.csv): Y2 KNN은 기사 단위 모델이므로 줄 비교표에 넣지 않았다. Y3 t-SNE는 분류 채점 대상이 아니다.
- [재채점 결과 설명](재채점_결과요약.txt)

## 이전 실행과 달라진 점

최초 [Y1–Y3 v1](../y1_y2_y3_v1/README.md)은 validation **Macro-F1**으로 기준값을 고르고 원문 동일 AI 줄을 줄 평가에서도 제외했다. 이번에는 원문 동일 AI 줄을 **학습에서만 제외**하고 T1 validation 23,000줄과 test 23,028줄을 모두 평가했다. 동일 AI 줄 304개와 310개도 평가에 포함했다.

[11월 23일 자체 T1 재평가](../../../other_experiments/seyong/protocol_v2/README.md)는 이미 대부분의 변경을 반영했으므로, 그 실행과 비교한 T1 F1·AUROC는 유지된다. 이번에는 팀 공통 코드의 **경계 정의와 T2 결과**까지 확인했다. 가장자리 AI 줄은 사람 줄과 실제로 이웃한 AI 줄로 정의하며, 부분 재작성에서 edge 1,200줄·inner 1,500줄이다. 이전 자체 구현의 1,800줄·900줄과 다르다.

## 검증과 실행 이력

- [공개된 팀 기준 실행 재현](team_control_verification.json): `klue-roberta_line_D0_s1`의 raw·HMM T1·T2 결과를 모두 정확히 재현했다. T1 test F1은 0.6821이다.
- [독립 검증](재채점_검증.json): 임계값, AI F1·AUROC, 유형별 F1, 경계 집단과 줄 수를 따로 계산했다.
- [점수와 데이터 해시](score_manifest.json): T2는 같은 기사에 여러 배치가 있으므로 순서 해시에 `source_id`, 유형, 줄 번호를 함께 사용했다.
- 두 모델을 고정된 기존 설정으로 복원했을 때 T1 점수의 최대 절대 오차는 validation·test 모두 **0**이었다. 기존 T1 배열은 바이트 단위로 보존하고 복원 모델로 T2 점수를 추가했다.
- T2 validation은 916기사행·13,796줄, test는 912기사행·13,912줄이다. 원래 기사 수는 각각 229편·228편이며 각 기사에 네 배치가 있다.

## Protocol 원본과 팀 코드의 차이

[사용한 Protocol 원본](Protocol_사용원본.md)은 이전 `Protocol.md`와 바이트까지 같다. 원본에는 AUROC 동점을 정렬 순서대로 처리한다는 문구가 있지만 최신 팀 코드는 평균 순위를 사용한다. **팀 비교표는 최신 팀 코드에 맞췄으며**, 원본문구대로 계산한 서열 AUROC는 [별도 대조표](AUROC_원본문구_팀코드_대조.csv)에 기록했다. 제공된 원본 파일은 수정하지 않았다.

## 점수 파일과 재채점

이 실험 폴더 안에 `PLCM_runs/`를 두어 이전 T1 실행과 함께 보관한다.

- [로지스틱 회귀 실행](PLCM_runs/seyong-week12_logistic_line_D0_s20261119/)
- [Y1 bigram 실행](PLCM_runs/seyong-y1_bigram_line_D0_s20261119/)

각 실행에는 `val_scores.npy`, `test_scores.npy`, `val_layout_scores.npy`, `test_layout_scores.npy`, `report.json`, `metrics.json`, `evaluation.log`가 있다. `.npy`는 원래 CSV의 기사·줄 순서에 맞춘 1차원 점수 배열이다. `metrics.json`의 `raw`가 주 결과이며 `hmm`는 보조 결과다.

저장소 루트에서 아래 폴더로 이동한 뒤, numpy가 설치된 Python으로 실행한다.

```powershell
cd experiments/seyong/protocol_regrade_20261126
python evaluation/evaluate_run.py PLCM_runs/seyong-week12_logistic_line_D0_s20261119 "C:/path/DATA_DIR"
python evaluation/evaluate_run.py PLCM_runs/seyong-y1_bigram_line_D0_s20261119 "C:/path/DATA_DIR"
```

`DATA_DIR`에는 원본 `plcm_v8_train.csv`, `plcm_v8_validation.csv`, `plcm_v8_test.csv`와 `layout/plcm_v8_layout_validation.csv`, `layout/plcm_v8_layout_test.csv`가 필요하다. 원문 기사 CSV·토큰 캐시·모델 가중치는 이 공개 폴더에 포함하지 않았다. [배치 생성 코드와 집계](evaluation/)도 원본 스냅샷으로 보관한다.

## 해석 범위

이번은 기존 D0 두 모델의 재채점이다. D1 재학습, 시드 3개의 평균·표준편차, 생성 모델을 제외한 학습, Y2의 줄 모델 전환은 수행하지 않았다. 기존 test를 다시 계산한 회고적 평가이며 새 독립 평가로 주장하지 않는다. T2는 같은 기사에 대한 통제 평가지만 생성 코드가 각 배치에서 선택하는 AI 위치는 달라 내용까지 완전히 고정한 순열 실험으로 해석하지 않는다.
