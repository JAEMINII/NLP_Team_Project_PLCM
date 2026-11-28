# 성민 파트 test 채점 결과

`S_test_seongmin.py` · Protocol.md 4장 규칙 · train으로만 학습, 설정은 validation으로 고른 그대로, test는 한 번만 채점

## 결과표 반영용

| Level | Method | AUROC val | AUROC test | F1 val | F1 test |
|---|---|---|---|---|---|
| Document | Char n-gram + IG + NB (IG 상위 500) | 0.684 | **0.708** | — | — |
| Document | Char n-gram BOW + NB | 0.599 | **0.601** | — | — |
| Line | Char n-gram + IG + NB (IG 상위 20000) | **0.716** | **0.713** | **0.553** | **0.551** |

- 공통: 문자 2~4gram, BOW(binary, min_df=2), MultinomialNB(α=1). 점수는 NB의 log P(AI) − log P(human).
- 문서 단위: human 0 vs AI 개입 1 (full·front·middle·end). 기준값이 없는 순위 지표라 F1은 내지 않았다.

## 줄 단위 val 수치가 바뀐 이유 (0.736 → 0.716)

기존 0.736 / 0.555는 원문과 글자까지 같은 AI 줄을 **채점에서도 뺀** 값이고, F1은 NB 기본 판정(log 비 > 0)이었다.
이번에는 팀 규칙대로 다시 계산했다.
- 원문과 같은 줄은 학습에서만 빼고 채점에는 넣는다 (모든 줄, micro).
- F1 기준값은 validation 1~99% 분위수 197개 후보 중 F1 최고값(IG: −1.705)을 test에 그대로 적용.

그래서 표에는 val도 새 값(0.716 / 0.553)으로 넣어야 test와 같은 기준이 된다.

## 참고

- 기존 표의 줄 단위 0.736 / F1 0.555는 사실 χ² 상위 20000 설정의 값이었다(IG 상위 20000은 0.736 / 0.552). 둘은 거의 같다. 같은 규칙으로 χ²를 채점하면 val 0.716 / test 0.711, F1 val 0.554 / test 0.551.
- 줄별 점수 파일(5장 형식, 원래 CSV 줄 순서): `PLCM_runs/seongmin_char-bow-IG20000-nb_line_D0/`, `PLCM_runs/seongmin_char-bow-chi220000-nb_line_D0/` (`val_scores.npy`, `test_scores.npy`, `metrics.json`)
- 전체 수치: `results/T_test_scores.csv`
