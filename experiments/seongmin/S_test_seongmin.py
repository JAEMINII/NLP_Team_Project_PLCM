# %% [markdown]
# # 성민 파트 test 채점 (팀 규칙 Protocol.md 4장 기준)
# - 모델·설정은 validation으로 이미 고른 것 그대로. train으로만 학습하고 test는 한 번만 채점한다.
# - 문서 단위: 문자 2~4gram BOW(binary) + NB, 같은 표현 + IG 상위 500 + NB
# - 줄 단위: 문자 2~4gram BOW(binary) + (IG / χ²) 상위 20000 + NB
#   - 채점 범위: 모든 줄(원문과 같은 줄 포함, micro). 원문과 같은 줄은 학습에서만 뺀다.
#   - F1 기준값: validation 점수의 1~99% 분위수 197개 후보 중 validation F1 최고값. test에 그대로 적용.
#   - 줄별 점수를 원래 CSV 줄 순서로 val_scores.npy / test_scores.npy에 저장한다(5장 형식).

# %%
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.naive_bayes import MultinomialNB

from common import OUT, class_counts, lecture_metrics, line_table, load_split, load_tokens, nb_score

train, val, test = load_split("train"), load_split("validation"), load_split("test")
tok = load_tokens()


def char_bow():
    return CountVectorizer(binary=True, min_df=2, analyzer="char", ngram_range=(2, 4), lowercase=False)


def top_cols(X, y, metric, k):
    m = lecture_metrics(class_counts(X, y))
    return np.argsort(-m[metric].values)[:k]


rows = []

# %% [markdown]
# ## 문서 단위 (human 0 vs AI 개입 1)

# %%
vec = char_bow()
X_tr = vec.fit_transform(train.text)
X_va, X_te = vec.transform(val.text), vec.transform(test.text)
y_tr = train.y.values

nb = MultinomialNB(alpha=1.0).fit(X_tr, y_tr)
rows.append(dict(level="Document", method="Char n-gram BOW + NB",
                 auroc_val=roc_auc_score(val.y, nb_score(nb, X_va)),
                 auroc_test=roc_auc_score(test.y, nb_score(nb, X_te))))

cols = top_cols(X_tr, y_tr, "IG", 500)
nb = MultinomialNB(alpha=1.0).fit(X_tr[:, cols], y_tr)
rows.append(dict(level="Document", method="Char n-gram + IG(500) + NB",
                 auroc_val=roc_auc_score(val.y, nb_score(nb, X_va[:, cols])),
                 auroc_test=roc_auc_score(test.y, nb_score(nb, X_te[:, cols]))))
print(pd.DataFrame(rows).round(3))

# %% [markdown]
# ## 줄 단위

# %%
L_tr = line_table(train, tok)  # 원문과 같은 줄은 학습에서 뺀다


def all_lines(df):
    return pd.DataFrame([dict(text=t, y=int(lab)) for r in df.itertuples()
                         for t, lab in zip(r.lines, r.line_labels)])


LA_va, LA_te = all_lines(val), all_lines(test)
vec = char_bow()
A = vec.fit_transform(L_tr.text)
B_va, B_te = vec.transform(LA_va.text), vec.transform(LA_te.text)
yl = L_tr.y.values


def best_threshold(y, s):
    cands = np.quantile(s, np.linspace(0.01, 0.99, 197))
    f1s = [f1_score(y, s > c) for c in cands]
    i = int(np.argmax(f1s))
    return cands[i], f1s[i]


for metric, label in [("IG", "Char n-gram + IG(20000) + NB"), ("chi2", "Char n-gram + chi2(20000) + NB")]:
    cols = top_cols(A, yl, metric, 20000)
    nb = MultinomialNB(alpha=1.0).fit(A[:, cols], yl)
    s_va, s_te = nb_score(nb, B_va[:, cols]), nb_score(nb, B_te[:, cols])
    th, f1_va = best_threshold(LA_va.y.values, s_va)
    rows.append(dict(level="Line", method=label,
                     auroc_val=roc_auc_score(LA_va.y, s_va), auroc_test=roc_auc_score(LA_te.y, s_te),
                     f1_val=f1_va, f1_test=f1_score(LA_te.y, s_te > th), threshold=th))
    run = Path(OUT) / "PLCM_runs" / f"seongmin_char-bow-{metric}20000-nb_line_D0"
    run.mkdir(parents=True, exist_ok=True)
    np.save(run / "val_scores.npy", s_va)
    np.save(run / "test_scores.npy", s_te)
    json.dump({k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in rows[-1].items()},
              open(run / "metrics.json", "w"), ensure_ascii=False, indent=2)

R = pd.DataFrame(rows)
R.to_csv(OUT / "T_test_scores.csv", index=False, encoding="utf-8-sig")
print(R.round(3).to_string())
