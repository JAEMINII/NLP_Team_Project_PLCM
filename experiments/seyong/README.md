# 세용: 확률·의미 기반 Y1–Y3

**최신 결과 2026-11-26:** [팀 공통 채점기로 T1·T2 재채점](protocol_regrade_20261126/README.md)을 완료했다. Week 12 줄 로지스틱 회귀는 T1 Test AI 줄 F1 `0.5431`, AUROC `0.7085`, T2 contig3/scatter3 F1 `0.4337/0.4331`; Y1 PPL은 T1 F1 `0.4786`, AUROC `0.4579`다. 팀원의 공개 기준 실행도 동일한 코드·자료로 정확히 재현했다. [최종 비교표](protocol_regrade_20261126/최종_팀공통_비교표.csv)와 각 실행의 네 점수 파일을 함께 보관한다. D1 재학습·3개 시드 반복은 이번 범위에 포함하지 않았다.

**실행 이력:** [11월 23일 자체 T1 재평가](../../other_experiments/seyong/protocol_v2/README.md) 및 기존 v1/Week 12 결과는 당시 설정을 보존한다. 최초 실행의 Macro-F1·동일 AI 줄 제외 평가와 최신 팀 채점기의 줄 평가를 구분한다.

추가 실험: [Week 12 감성 분석 실습의 단어사전·지도학습 방법을 AI 개입 탐지에 전이](week12_transfer/README.md). 기존 Y1–Y3와 같은 배포 데이터·분할에서 문서/줄을 평가했으며, 감성 정답을 AI 정답으로 혼동하지 않았다.

세용이 수행한 전체 10,000기사 실험의 코드, 실행된 노트북, 집계 결과와 그림을 보관한다. `jaemin` 브랜치와 같이 담당자별 `experiments/{이름}/` 구조를 사용한다.

**실험 상태: 기존 Y1–Y3 v1 결과 보존.** 참고한 [공통 프로토콜 제안](https://github.com/JAEMINII/NLP_Team_Project_PLCM/blob/3e5bd7818b7fe916baafb6fa3d8297c809322c31/docs/experiment_protocol.md)은 제안 초안이다. 아래 결과를 해당 초안으로 재실행한 점수나 재민의 줄 분류기와 동일 조건의 성능으로 표시하지 않는다. 원래 모델과 수치를 유지하고, 조건 차이를 명시했다.

## 파일

- [최종 분석 보고서](y1_y2_y3_v1/최종_분석결과_세용.md)
- [실행 완료 노트북](y1_y2_y3_v1/세용_Y1_Y2_Y3_전체10000기사.ipynb)
- [구현 코드](y1_y2_y3_v1/src/): 전처리·PPL·FastText·PV-DBOW·TF-IDF+LSA·cosine KNN·t-SNE·OOF·검증
- [Validation 비교표](y1_y2_y3_v1/results/experiment_comparison.csv), [고정 설정 Test 비교표](y1_y2_y3_v1/results/final_test_comparison.csv)
- [PPL 분포](y1_y2_y3_v1/results/y1_ppl_distributions.png), [t-SNE](y1_y2_y3_v1/results/y3_tsne.png)
- [전체 실행의 검수 기록](y1_y2_y3_v1/results/verification_report.json), [Git 공개 범위와 원본 해시](y1_y2_y3_v1/publication_manifest.json)
- [본문을 제외한 오류 사례 5개](y1_y2_y3_v1/results/y1_line_error_cases.csv)

## 실험 기록

- 담당: 세용
- 코드: `experiments/seyong/y1_y2_y3_v1/src/`
- 데이터: 제공된 PLCM v8 전체 10,000기사. 기존 source_id별 train 7,000 / validation 1,500 / test 1,500 유지
- 입력: Y1은 문서·줄, Y2는 문서. 기사 본문 이외 생성자·모델명·품질 상태·정답 위치는 피처로 사용하지 않음
- 위치 특징: 사용하지 않음
- 전처리: Okt `norm=False, stem=False`, 모든 품사 유지, 불용어·문장부호 제거 없음. 문서는 줄 토큰을 연결
- 사전학습 가중치·외부 임베딩: 사용하지 않음. 원래 train에서만 학습
- seed: **20261119**, 단일 worker
- Y1: train human 1,400기사의 add-1 bigram LM. 낮은 PPL을 AI 방향으로 사전 고정하고 문서·줄 threshold를 validation Macro-F1으로 선택
- Y1 threshold: 문서 `-9.226254177363145`, 줄 `-8.515335792768363`; score는 **-mean_NLL**이며 AI 확률이 아님
- Y2: FastText 평균 / Doc2Vec PV-DBOW / TF-IDF+LSA, 각 100차원, L2 정규화·cosine KNN. 모든 k 후보와 결과는 [validation grid](y1_y2_y3_v1/results/y2_validation_grid.csv)에 기록
- 최종 Y2 선택: validation Macro-F1, AUROC, 작은 k 순으로 **FastText 평균, k=1** 선택. validation Macro-F1 `0.5285`, AUROC `0.5279`
- Y3: 선택한 FastText 벡터로 test 유형별 150개, 총 750개 시각화. perplexity=30. trustworthiness=0.9718은 이웃 보존 정도이며 탐지 점수가 아님
- OOF: 원래 train을 변형별 층화 5-fold로 분할. 각 fold는 5,600기사로 표현·KNN을, 그중 human 1,120기사로 LM을 학습하고 나머지 1,400기사 점수를 생성
- Test 실행 날짜: **2026-11-21**. 기존 pilot test 15기사도 원래 분할대로 포함
- 품질 정책: human 2,000 / pass 4,982 / review_needed 3,018을 원상태로 포함. 검토대기 기사를 승인 처리하지 않음
- 줄 평가: 전체 153,487줄 중 동일 AI 줄 1,862개를 제외한 151,625줄. test는 22,718줄

## Test 결과

| 실험 | 단위 | Macro-F1 | AUROC | AI 양성 F1 |
|---|---|---:|---:|---:|
| Y1 PPL | 문서 | 0.4871 | 0.4318 | 0.8506 |
| Y1 PPL | 줄 | 0.4677 | 0.4501 | 0.2515 |
| Y2 FastText + KNN(k=1), 선택됨 | 문서 | 0.5117 | 0.5117 | 0.8187 |
| Y2 PV-DBOW + KNN(k=1) | 문서 | 0.5029 | 0.5029 | 0.7985 |
| Y2 TF-IDF+LSA + KNN(k=1) | 문서 | 0.4763 | 0.4763 | 0.7898 |

해석: 고정한 PPL 방향은 사람/AI를 잘 구분하지 못했고, 선택된 문서 KNN도 AUROC 약 0.512로 구분력이 약했다. 문서가 AI 80%인 자료이므로 정확도·AI 양성 F1만으로 성능을 판단하지 않는다. 원래 전체 실행은 검사항목 6개, 지표 60행 재계산, 파일 83개 해시, OOF 분리와 노트북 7셀 실행 검증을 통과했다.

## jaemin 기준과의 차이

비교 기준은 위 커밋의 프로토콜 초안과 [재민 평가·후처리 설명](https://github.com/JAEMINII/NLP_Team_Project_PLCM/blob/3e5bd7818b7fe916baafb6fa3d8297c809322c31/experiments/jaemin/evaluation_and_postprocess.md)이다. 초안과 실제 재민 실행의 seed 등도 다를 수 있으므로 개별 실험 기록을 확인한다.

| 항목 | 이 v1에서 실제 수행 | jaemin 초안 / 평가 설명 |
|---|---|---|
| 주 과제 | 별도 문서 분류 + 줄 PPL | 줄 분류, 기사는 줄 점수 max로 집계 |
| threshold 선택 | validation Macro-F1 | validation AI 줄 F1 |
| seed | 20261119 | 초안 20261116; 실제 실행은 코드별 기록 |
| 품질 제외 | review_needed도 포함 | 초안은 pass가 아닌 생성본 제외 |
| 동일 AI 줄 | 학습·줄 평가에서 제외 | 재민 평가 설명은 학습만 제외, 평가에는 포함하고 제외 결과도 별도 보고 |
| 공유 점수 | 5열 `source_id,variant_type,line_idx,score,split`; PPL=-NLL | 4열 `source_id,line_idx,score,pred`; 0~1 점수 |
| 공통 evaluate.py | 사용하지 않음. 원래 구현의 독립 검증 결과 | 초안의 공통 평가기로 통일 예정 |

따라서 공통 최종 성능표에 동일 조건으로 합치려면 배포 데이터·제외 목록을 확정하고, 줄 중심 과제·threshold·seed·동일 AI 줄 정책에 맞춘 **새 버전 실험**이 필요하다. v1 결과를 사후에 바꿔 해당 조건을 충족한 것처럼 표시하지 않는다. HMM 후처리나 KLUE 모델 결과도 이 v1에 포함시키지 않았다.

## 데이터와 재실행

원문 및 가공 기사 CSV, 대용량 줄 예측 CSV, 모델 가중치, 벡터 배열, Java·가상환경·토큰 캐시는 저장소에 포함하지 않는다. 본문이 없는 소형 문서 점수·집계표·fold 메타데이터만 공개한다. 데이터는 [팀 자료 폴더](https://drive.google.com/drive/folders/1SoxMtWy9KBAVrUR7IgLFanO5ptqPDx7B?hl=ko)에서 별도로 준비한다. 전체 로컬 결과 ZIP은 원문 데이터가 포함되어 Git에 올리지 않았다.

Python 3.12, Windows PowerShell 기준으로 저장소 루트에서 실행한다.

```powershell
cd experiments/seyong/y1_y2_y3_v1
python .\src\prepare_environment.py
$env:DATASET_ZIP = "C:\path\DATASET-20261119T054025Z-1-001.zip"
.\run_full.ps1
```

ZIP을 지정하는 대신 원본 네 CSV를 `y1_y2_y3_v1/data/`에 배치해도 된다. [데이터 배치 안내](y1_y2_y3_v1/data/README.md)를 확인한다. `run_full.ps1`은 프로젝트 루트에서 커널을 실행하므로 노트북은 위 경로에서 실행한다. 원래 보고서·노트북 출력의 옛 PC 절대 경로는 실행 당시 이력이다.

Git 공개본만 검사하려면 저장소 루트에서 다음을 실행한다. 모델을 재학습하지 않는다.

```powershell
python experiments/seyong/verify_publication.py
```

전체 검증기 `src/verify_outputs.py`는 원본 데이터·대용량 예측·벡터가 모두 있어야 한다. 저장소의 `verification_report.json`은 원래 전체 실행의 검증 이력이며, 일부 파일을 제외한 Git 공개본 전체를 검증했다는 뜻이 아니다. `.gitattributes`는 공개한 원본 파일의 해시가 Windows 줄바꿈 변환으로 바뀌는 것을 막는다.
