# 민서 할 일: 최종 프로토콜로 KoELECTRA 재평가 + Kanana 판정기

작성 2026-11-23 · 민서 · 기준 문서: `main` 브랜치 `Protocol.md`(2026-11-23) + 재민 님과 최종 확정한 내용

## 0. 확정 사항

1. **Kanana는 Kanana-2 1.3B 하나만 쓴다.** 다른 크기(3B, 8B 등)는 쓰지 않는다.
2. **Kanana는 판정기로 쓴다.** KoELECTRA처럼 AI/사람 정답으로 파인튜닝해서 줄마다 "AI일 확률"을 직접 낸다. GPT-2처럼 PPL이나 로그비를 뽑는 지표 추출기로 쓰지 않는다.
3. **Kanana 학습 없는 점수(PPL, Binoculars)는 하지 않는다.** Protocol 6장 5번 항목은 이 판정기 실험으로 대체한다.

## 1. 데이터와 평가 세트

| 이름 | 내용 | 쓰임 |
|---|---|---|
| D0 | 지금 train 그대로 (7,000기사) | 학습 |
| D1 | D0 + train의 full 기사로 만든 배치 섞인 기사 (AI 줄 1~5줄, 연속 또는 흩어짐) | 학습 |
| T1 | 원래 validation·test (각 1,500기사) | 주 지표 |
| T2 | validation·test의 full 기사로 만든 배치 통제 세트: `contig3` / `scatter3` / `single1` / `contig5` | 연속 구조 의존 측정 |

**파일 위치:** 팀 Drive `비정형데이터분석_팀플_PLCM / PLCM_본생성_v8 / output / DATASET /`

| 세트 | 파일 | Drive 파일 ID | 규모 |
|---|---|---|---|
| D0 | `plcm_v8_train.csv` | `161S2yEVWt9pDvX6v9fTbLBjhg_lyVXMl` | 7,000기사 |
| D1 | `New_test_dataset/plcm_v8_train_D1.csv` | `1ltcY5YiFqdDlhtLHJPFFxY3FgoLDUSUz` | 9,246기사 (원래 7,000 + 배치 섞인 기사 2,246), AI 줄 비율 28.8% |
| T1 validation | `plcm_v8_validation.csv` | `1RdhPHjXfBz6Vf9p1ibpWKcIPYLEnOcCa` | 1,500기사 |
| T1 test | `plcm_v8_test.csv` | `1wmnC8NCQ30Zl_RzawHql6dOVlXnW8k-3` | 1,500기사 |
| T2 validation | `New_test_dataset/plcm_v8_layout_validation.csv` | `1wcrz9SvERA8riuP5BSknUZTvuiOd3j_B` | full 기사 229건 × 배치 4종 = 916행 |
| T2 test | `New_test_dataset/plcm_v8_layout_test.csv` | `1U8obuaykMThMN2noCzbUBoUBspl44wN_` | full 기사 228건 × 배치 4종 = 912행 |

- 만든 설정과 개수는 같은 폴더의 `layout_build_report.json`에 있다(시드 20261123, 줄 대응 유사도 0.3 이상, 원래 기사당 증강 2건).
- **컬럼은 원래 CSV와 같다**(`text`, `line_labels`, `unchanged_ai_line_indices`, `variant_type`, `generator_model_id`). 그래서 지금 `common.load_articles`로 그대로 읽을 수 있다. 추가 컬럼은 `source_id`, `num_lines`, `ai_line_count`, `ai_positions`다.
- T2의 `variant_type`은 `contig3` / `scatter3` / `single1` / `contig5`다(각 229건, validation 기준). D1의 증강 기사는 `aug_contig1~5`, `aug_apart1~5`(1~5줄, 연속 또는 흩어짐)다.
- 기사 원문이 들어 있어서 저장소에는 올리지 않는다.

## 2. 할 일 A: KoELECTRA-small 재평가

**왜 다시 학습해야 하나:** 1·2차 실행은 점수 파일만 저장하고 모델 파일은 저장하지 않았다. 그래서 기존 모델로 T2를 다시 채점할 수 없고, 새 프로토콜 조건으로 다시 학습한다(실행당 T4 약 10~15분).

**돌릴 조합** (Protocol 3장의 4칸)

| | 줄 하나만 | 기사 전체 |
|---|---|---|
| D0 | ○ | ○ |
| D1 | ○ | ○ |

- 모델: `monologg/koelectra-small-v3-discriminator`
- 학습률: 5e-5 (2차 탐색 결과. 줄 하나만 입력에서 1e-4는 학습이 무너짐)
- 시드: 3개 (Protocol 4장 "주요 설정은 시드 3개")
- 앞뒤 1~2줄 입력은 새로 돌리지 않는다. 1·2차 결과(test F1 0.777)는 참고로만 남긴다.
- 방법: Protocol대로 재민 님 스크립트(`klue_roberta_line_v2.py --context 0`, `klue_roberta_article.py`)를 `--model`만 바꿔 쓸지, 우리 `01_koelectra.py`에 D1·T2·기사 전체 입력을 추가할지 정한다. 같은 스크립트를 쓰는 쪽이 비교가 깔끔하다.
- 실행 수: 4칸 × 시드 3개 = 12회, T4 약 2~3시간.

## 3. 할 일 B: Kanana-2 1.3B 판정기

**구조**
- 디코더 모델에 분류층을 붙여 파인튜닝한다. 마지막 토큰의 표현으로 판정한다.
- 줄 하나만 입력: 대상 줄만 넣는다.
- 기사 전체 입력: Protocol대로 인코더와 같은 "줄마다 토큰 표현 평균" 구조를 쓴다. 최대 입력 길이는 결과표에 기록한다.
- T4(16GB)에서 1.3B를 통째로 학습할 수 없으므로 LoRA(`peft`)로 학습한다.

**돌릴 조합:** 위와 같은 4칸(D0/D1 × 줄 하나만/기사 전체)을 목표로 한다. 시간이 모자라면 줄 하나만 × D0·D1을 먼저 한다.

**실행 환경:** Kaggle. 실행당 몇 시간이 걸려서 백그라운드 실행과 12시간 세션이 필요하다.
- 데이터: 인터넷을 켜고 Drive에서 받거나, 비공개 Kaggle Dataset으로 올린다.
- GitHub 토큰은 Kaggle Secrets에 넣는다.
- 중간에 끊겨도 이어서 할 수 있게 체크포인트를 저장한다.
- 결과는 `/kaggle/working`에 저장되므로 Drive나 저장소로 옮긴다.

**시간 어림 (T4 1장, LoRA)**
- 줄 하나만, D0, 1 epoch: 약 2~3시간
- D1은 데이터가 늘어난 만큼 더 걸린다
- 시드는 우선 1개로 하고, 시간이 남으면 늘린다

## 4. 모든 실행의 공통 출력 (Protocol 5장)

- 점수 파일 4개 (원래 CSV의 줄 순서)
  - `val_scores.npy` (T1 validation), `test_scores.npy` (T1 test)
  - `val_layout_scores.npy` (T2 validation), `test_layout_scores.npy` (T2 test)
- 공통 평가 스크립트 `eval_protocol.py`로 만든 `metrics.json` (`python eval_protocol.py --run <실행 폴더>`). 재민 님 공통 스크립트가 아직 없어서 Protocol 4장 정의대로 직접 만들었다. 나중에 재민 님 스크립트가 나오면 같은 점수 파일로 다시 계산해서 숫자를 맞춰 본다.
  - 주 지표: T1 test AI 줄 F1, AUROC
  - 유형별 F1, human 기사 오탐률
  - 경계 지표: 옆 사람 줄 오탐률, 먼 사람 줄 오탐률, 가장자리·안쪽 재현율
  - 연속성: T2 배치별 F1·AUROC, `contig3` − `scatter3` F1 하락폭
- 폴더 이름: `PLCM_runs/<모델>_<입력>_<데이터>_s<시드>/`
  - 예: `koelectra-small_line_D1_s1`, `kanana-2-1.3b_article_D0_s1`
- 함께 둘 것: `report.json`(설정, 모델 크기, 최대 입력 길이, 학습 시간, GPU), 로그
- 기준값은 T1 validation에서 정하고 T2에도 그대로 쓴다. test는 한 번만 평가한다. HMM 같은 후처리는 쓰지 않는다.

## 5. 진행 순서 (발표 11/30 기준)

| 순서 | 할 일 | 환경 | 시간 | 상태 (11/25) |
|---|---|---|---|---|
| 1 | 재민 님께 남은 확인 사항 묻기 (D1·T2 파일 확인, `eval_protocol.py` 작성 완료) | | | 완료 |
| 2 | KoELECTRA 학습·평가 코드를 프로토콜 형식에 맞추기 | 로컬 | | 완료 (`08_final_protocol.py`) |
| 3 | KoELECTRA 4칸 × 시드 1개 먼저 실행, 결과 확인 | Colab | 약 1시간 | 완료 |
| 4 | Kanana 판정기 코드 작성, 작은 데이터로 동작 확인 | Kaggle | | 완료 |
| 5 | Kanana 줄 하나만 × D0·D1 실행 | Kaggle | 각 수 시간 | 완료 |
| 6 | KoELECTRA 시드 2개 추가 | Colab | 약 2시간 | 미실행 (GPU 사용량 제한) |
| 7 | Kanana 기사 전체 × D0·D1 (시간 되면) | Kaggle | | 완료 (Colab) |
| 8 | 결과표 정리, README에 3차 기록, `Experiments.md` 민서 부분 갱신 | | | 결과표·기록 완료 (`최종 실험 결과.md`), `Experiments.md` 요청 남음 |

## 6. 하지 않는 것

- Kanana 학습 없는 점수(PPL, Binoculars)
- Kanana-2 1.3B 이외의 Kanana 모델
- KoELECTRA 앞뒤 1~2줄 입력 새 실행
- HMM 등 줄 라벨 전이 후처리
- 기사 안 줄 섞기 실험(`--shuffle_ctx`, 3차 코드): D1이 같은 목적을 더 현실적으로 다뤄서 보류

## 7. 확인할 것 (재민 님께)

- [x] D1, T2 파일의 Drive 경로와 컬럼 구성 (1장에 정리)
- [x] 최종 확정하면서 `Protocol.md`에서 바뀐 부분: 없음
- [x] 공통 평가 스크립트: 재민 님 것이 아직 없어서 `eval_protocol.py`를 직접 만듦. 재민 님 스크립트가 나오면 결과를 맞춰 볼 것
- [x] KoELECTRA를 재민 님 스크립트로 돌릴지, 내 스크립트를 맞출지: 재민 님 스크립트가 D1·T2를 지원하지 않아 같은 구조로 `08_final_protocol.py`를 새로 만듦
- [x] Kanana-2 1.3B의 정확한 Hugging Face 모델 이름과 사용 동의(로그인) 필요 여부: `kakaocorp/kanana-2-1.3b-base`, 로그인 불필요, `trust_remote_code`와 transformers 4.57 필요
- [x] Kanana 시드를 1개로 해도 되는지: 시드 1개로 진행, 결과표에 밝힘
