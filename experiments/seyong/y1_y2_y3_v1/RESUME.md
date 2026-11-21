# 전체 데이터 실험 재개 안내

이 프로젝트는 세용 Y1·Y2·Y3 전체 10,000기사 실행용이다. 원본 100기사 pilot 결과는 별도 폴더에 보존했다.

Windows PowerShell에서 다음을 실행하면 저장된 전처리·완료 단계·모델·OOF fold를 확인하고 이어서 진행한다.

```powershell
cd "C:\Users\psy\Documents\ChatGPT\비정형\plcm_v8_full"
.\run_full.ps1
```

이미 실행 중인 분석은 그대로 기다린다. 분석 프로세스가 종료되거나 중단된 뒤 위 명령으로 재개한다.

- `protocol.json`: 실행 전에 고정한 실험 설정과 pilot 대비 변경 사항.
- `data/okt_tokens.sqlite3`: 줄별 Okt 토큰. 25기사마다 저장하며 본문·분석기·Java 해시로 재사용 여부를 확인한다.
- `data/dataset_report.json`: 원본 전체 23열, source_id 분할, 줄 정답, 품질 상태 검증.
- `results/progress.json`: 단계별 진행·완료·중단 상태.
- `results/checkpoints/`: 완료 단계와 모델 벡터의 체크포인트.
- `results/oof_folds/`: 이후 결합용 train OOF의 fold별 결과와 학습·평가 ID.
- `세용_Y1_Y2_Y3_전체10000기사.ipynb`: 완료한 셀부터 출력이 저장된다.
- `results/summary.json`, `최종_분석결과_세용.md`: 모든 단계 완료 후 최종 생성된다.

다른 PC에서 실행할 때는 Python 3.12를 준비하고 `python .\src\prepare_environment.py`를 먼저 실행한다. 첫 환경 준비에는 패키지·Java 다운로드가 필요하다. 원본 데이터는 `data/`의 네 CSV 또는 `DATASET_ZIP` 환경변수가 가리키는 ZIP으로 지정할 수 있다. 기존 파일을 임의로 수정하면 무결성 검증이 실패하거나 관련 체크포인트를 새로 계산한다.
