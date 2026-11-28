# 원본 데이터 배치

AI-Hub 기사 본문을 포함한 CSV는 저장소에 넣지 않는다. 팀이 배포한 원본 데이터를 로컬에서만 준비한다.

다음 중 하나를 사용한다.

1. PowerShell에서 `DATASET_ZIP` 환경변수를 배포 ZIP의 절대 경로로 지정한다.
2. 이 폴더에 `plcm_v8_all.csv`, `plcm_v8_train.csv`, `plcm_v8_validation.csv`, `plcm_v8_test.csv`를 배치한다.

이 v1은 기사 10,000건과 기존 7,000/1,500/1,500 분할, 원본 23개 열을 검증한다. `dataset_report.json`과 `../source_bundle_manifest.json`에 원래 파일의 SHA-256이 있다. 데이터가 바뀌면 새로운 실험으로 취급하고 이전 결과와 구분해야 한다.

기사 CSV, line_manifest, SQLite 토큰 캐시를 실수로 커밋하지 않도록 상위 `.gitignore`에 제외 규칙을 두었다.
