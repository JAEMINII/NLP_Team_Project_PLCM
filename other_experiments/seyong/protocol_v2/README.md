# 세용: 2차 프로토콜 T1 줄 단위 재평가

**후속 결과 2026-11-26:** [팀 공통 채점기의 T1·T2 재채점](../protocol_regrade_20261126/README.md)을 완료했다. 아래의 T2·공통 채점기 대기 표시는 11월 23일 실행 당시 상태다. 최신 결과는 후속 기록을 사용하며, 이 문서는 자체 평가기와 당시 경계 정의를 보존한다.

팀 [Protocol.md](../../../Protocol.md)의 **T1 원래 validation/test**를 세용의 줄 단위 두 방법에 적용한 별도 실행이다. 기존 [Y1–Y3 v1](../y1_y2_y3_v1/README.md) 및 [Week 12 추가 실험](../week12_transfer/README.md)의 원래 점수와 선택 기준을 덮어쓰지 않는다. `main`에서 새로 정한 규칙을 `seyong` 브랜치에 병합했으며, AUROC의 동점 처리 문구를 표준 평균 순위로 바로잡았다.

## 완료 범위

| 프로토콜 항목 | 상태 |
|---|---|
| D0 원래 train: 동일 AI 줄은 학습에서 제외 | 완료. Week 12 로지스틱은 전체 train 107,459줄 중 1,248줄을 제외한 106,211줄로 학습했다. Y1은 별도로 사람 train 기사 1,400건만으로 LM을 학습했다. |
| T1 validation/test 줄 점수 | 완료. 각각 원래 CSV 줄 순서의 23,000줄 / 23,028줄 **전부** 평가. 원문과 동일하게 남은 AI 줄 304/310개도 포함. |
| Validation AI 줄 F1로 임계값 선택 | 완료. 1~99% 197개 분위수 후보, 동점이면 높은 임계값. Week 12 모델의 1gram/1~2gram 후보도 validation AI F1로 선택. |
| T1 AI 줄 F1·AUROC·유형·human 오탐·경계 진단 | 완료. AUROC 동점은 `roc_auc_score`의 표준 처리. 경계 진단 정의는 아래에 명시. |
| T2 배치 통제 세트와 네 점수 파일 | **대기.** 팀의 T2 validation/test 원문 대응 파일이 아직 제공되지 않았다. `val_layout_scores.npy`·`test_layout_scores.npy`는 만들지 않았다. |
| D1 배치 증강 train 비교 | **대기.** 팀의 D1 파일과 공통 학습 조건이 아직 제공되지 않았다. 현재는 D0만 실행했다. |
| 시드 3개 평균·표준편차 | **대기.** 현재 시드 `20261119` 한 개의 회고적 T1 결과다. |
| 팀 공통 평가 스크립트 대조 | **대기.** Protocol 문서는 있으나 공통 평가 스크립트가 아직 올라오지 않았다. 자체 평가기와 별도 검증기로 결과를 확인했다. |

현재 최종 조립 CSV의 `source_id`와 제목은 모두 1만 개 고유하므로 그것만으로는 T2에 필요한 **같은 기사의 사람 원문·AI 재작성본 쌍**을 연결할 수 없다. 팀에서 대응 파일을 공유해야 T2를 평가할 수 있다. T2는 기존 test 기사를 재배치한 통제 평가로, 외부의 새 기사 세트라고 부르지 않는다.

## T1 Test 결과

| 방법 | Val AI 줄 F1 | Test AI 줄 F1 | Test AUROC | Human 기사 줄 오탐률 | Test AI 줄 재현율 |
|---|---:|---:|---:|---:|---:|
| 모두 AI로 판정 | — | 0.4796 | 0.5000 | 100.0% | 100.0% |
| Y1 사람 bigram PPL, 원래 점수 방향 고정 | 0.4779 | 0.4786 | 0.4579 | 99.2% | 99.2% |
| Week 12 형태소 1~2gram 로지스틱 회귀 | **0.5436** | **0.5431** | **0.7085** | **38.0%** | 68.2% |

모든 지표는 T1 test 23,028줄(사람 15,764 / AI 7,264)을 모아 계산했다. Week 12 모델은 validation에서 1~2gram을 선택했다. Test에서 TP 4,956, FP 6,031, FN 2,308, TN 9,733이다. 사람 기사 자체의 4,591줄에서는 38.0%를 오탐했다. 여전히 오탐·미탐이 많아 실사용 가능한 탐지기로 해석하지 않는다.

Y1의 점수 `-mean_NLL`은 **낮은 PPL=AI**라는 이전에 고정한 가설을 유지했다. 새 임계값에서 거의 모든 줄을 AI로 판정해 F1이 모두 AI 기준선과 비슷하다. Test를 보고 점수 방향을 뒤집지 않았다.

### Week 12 모델의 유형·경계 진단

| 유형 | Test AI 줄 F1 |
|---|---:|
| front | 0.4384 |
| middle | 0.4277 |
| end | 0.3903 |
| full | 0.8099 |

부분 재작성 기사에서 AI 구간 바로 앞뒤 사람 줄의 오탐률은 37.2%(1,200줄), 그 밖의 사람 줄은 38.5%(9,973줄)이다. 3줄 구간의 첫·마지막 AI 줄 재현율은 67.6%(1,800줄), 가운데 AI 줄은 70.3%(900줄)이다. 경계 집단 정의는 [`evaluate_t1.py`](evaluate_t1.py)에 있으며, 팀 공통 평가기의 정의가 나오면 그 기준으로 다시 확인한다.

## 점수 파일·실행

- [T1 비교표](t1_comparison.csv)는 두 방법과 모두 AI 기준선을 같은 23,028줄 기준으로 나란히 보여준다.
- [Week 12 run](../../../PLCM_runs/seyong-week12_logistic_line_D0_s20261119/) · [Y1 run](../../../PLCM_runs/seyong-y1_bigram_line_D0_s20261119/): `val_scores.npy`, `test_scores.npy`, `metrics.json`, `report.json`, validation 선택 및 검증 기록.
- 각 `.npy`는 `float64` 1차원 배열이며 원래 분할 CSV의 **기사 행 순서, 기사 안 줄 순서**에 따른다. 점수에 기사 본문은 없다. 기사별 ID·줄 번호의 순서 SHA-256은 `metrics.json`에 기록했다.
- `metrics.json`의 T2·D1 상태는 대기로 명시하고, 없는 점수 파일을 생성하지 않았다.
- [검증기](verify_t1.py)는 원래 CSV의 23,000/23,028줄 정답, 304/310개 동일 AI 줄의 평가 포함, 임계값 197개 후보, AI F1·AUROC·유형별 F1 및 점수 해시를 다시 확인한다. 두 run 모두 통과했다.

기존 Y1–Y3와 같은 Python 환경 및 팀 데이터 CSV·Okt 캐시를 준비하고, 저장소 루트에서 실행한다.

```powershell
python experiments/seyong/protocol_v2/run_t1.py --method week12_logistic --data-dir "C:\path\plcm_v8_full\data"
python experiments/seyong/protocol_v2/run_t1.py --method y1_bigram --data-dir "C:\path\plcm_v8_full\data"
python experiments/seyong/protocol_v2/verify_t1.py --data-dir "C:\path\plcm_v8_full\data" --run-dir PLCM_runs/seyong-week12_logistic_line_D0_s20261119
```

기사 단위 Y2 FastText/Doc2Vec/LSA는 줄별 점수가 없으므로 이 T1 줄 표에 옮기지 않았다. 줄 모델로 새로 구현·학습하는 것은 별도 실험이다. 앞서 제안한 연속 3줄 점수 집계는 데이터의 3줄 구조를 전제하므로 Protocol에 따라 **보조 결과**로만 다뤄야 한다.

이 T1 test는 이전 Y1–Y3 및 Week 12 실험에서 이미 확인한 분할을 다시 평가한 **회고적 비교**다. 새 방법의 독립적인 최종 성능을 주장하려면 처음 보는 기사/생성 모델 자료를 별도로 확보해야 한다.
