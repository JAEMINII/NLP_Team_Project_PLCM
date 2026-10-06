# NLP_Team_Project_PLCM

비정형데이터분석 수업의 한국어 뉴스 기사 AI 생성 여부 탐지 프로젝트입니다.

## 팀 자료

[Google Drive 프로젝트 폴더](https://drive.google.com/drive/folders/1SoxMtWy9KBAVrUR7IgLFanO5ptqPDx7B?hl=ko)

[Team Proposal](docs/team_proposal.md) · [원본 Word 파일](docs/team_proposal.docx)

## 실험 방향

- AI-Hub 신문기사 원문과 LEDE의 AI 생성 기사를 연결
- IB, NG, WE, SC 생성 전략별 탐지 성능 비교
- 문자 n-gram 기반 모델과 신경망 기반 모델 비교

## 진행한 실험

- 네 생성 전략(IB, NG, WE, SC)에 문자 2~4-gram 탐지기를 적용하고, 전략별 성능과 글 길이만 사용한 대조 모델을 비교했습니다.
- IB 자료에서는 사람 원문과 AI 글을 동일하게 정규화한 뒤 원문 ID 기준으로 분할해 학습·평가했습니다.
- 생성 모델 제외, 글 길이 맞춤, 정답 무작위 섞기 점검을 해 보았습니다. 높은 점수는 현재 자료 내부의 결과로 해석합니다.

코드와 자세한 방법·결과는 [네 전략 실험 안내](data_processed/demo_guide_ko.md), [IB 실험 안내](data_processed/ib_ngram/README.md)에 정리했습니다. 원본 및 가공 기사 CSV는 저장소에 포함하지 않았으며, 실행할 때는 [팀 자료 폴더](https://drive.google.com/drive/folders/1SoxMtWy9KBAVrUR7IgLFanO5ptqPDx7B?hl=ko)의 데이터를 `data_processed/` 아래 해당 경로에 배치해야 합니다.
