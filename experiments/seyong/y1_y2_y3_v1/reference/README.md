# 세용 파트 (Y1~Y3) 실험 코드

노션 「성민 세용 파트배분」의 세용 파트를 수업 실습 방식대로 짜 둔 기본 코드예요.
설정값은 실습 기본값 위주로 넣어 둔 초안이니 자유롭게 바꿔서 쓰시면 됩니다.

## 파일
- `Y_seyong.ipynb` : Y1 Perplexity(bigram LM) / Y2 k-NN 표현 비교(TF-IDF·LSA·FastText·Doc2Vec) / Y3 t-SNE
- `common.py` : 데이터 불러오기, 줄 단위 표 만들기, 점수 계산
- `00_preprocess.py` : 전체 기사 Okt 형태소 분석 → `cache/okt_tokens.pkl` (한 번만, 약 6분)

## 실행
1. 이 폴더를 `Team9/` 아래에 두면 `Team9/로데이터/DATASET/plcm_v8_*.csv`를 자동으로 읽어요.
   (다른 곳에 두면 폴더 안에 `data/`를 만들고 csv 4개를 넣으면 돼요)
2. `pip install konlpy gensim scikit-learn scipy matplotlib` (konlpy는 Java 필요)
3. `python 00_preprocess.py`
4. `Y_seyong.ipynb` 실행 (약 4분) → `results/`에 표·그림 저장

## 공통 규칙 (노션과 동일)
- train으로 학습, validation으로 채점. test는 아직 사용 안 함
- 과제 A: human(0) vs AI 개입(1) / 과제 B: 줄 단위, 원문과 똑같이 남은 줄 제외
- 불용어·문장부호 제거 안 함, 주 지표 AUROC
