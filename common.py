"""Shared helpers for the PLCM v8 classic-method experiments (Team 9).

Course references
- Week 3  : Okt morphological analysis (01_text_preprocessing, 03_bag_of_words §6)
- Week 7  : the lecture's ten feature-selection metrics (07_feature_selection, all_metrics)
- Week 10 : Naive Bayes / k-NN (09_naive_bayes_and_knn)
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score

ROOT = Path(__file__).resolve().parent
# Team9 폴더 구조: Team9/실험_수업방법론/ (이 코드) , Team9/로데이터/DATASET/ (plcm_v8_*.csv)
DATA = next((p for p in [ROOT.parent / "로데이터" / "DATASET", ROOT / "data"] if (p / "plcm_v8_train.csv").exists()),
            ROOT / "data")
CACHE = ROOT / "cache"
OUT = ROOT / "results"
CACHE.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

SEED = 42
TYPES = ["human", "full", "front", "middle", "end"]


# ---------------------------------------------------------------- data
def load_split(split: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / f"plcm_v8_{split}.csv", dtype=str, keep_default_na=False)
    df["y"] = (df.variant_type != "human").astype(int)          # task A: 1 = AI involved
    df["lines"] = df.text.str.split("\n")
    df["line_labels"] = df.line_labels.apply(json.loads)
    df["unchanged"] = df.unchanged_ai_line_indices.apply(json.loads)   # 0-based line numbers
    return df.reset_index(drop=True)


def load_tokens() -> dict:
    """source_id -> list of token lists (one per line), built by 00_preprocess.py with Okt.morphs."""
    with open(CACHE / "okt_tokens.pkl", "rb") as f:
        return pickle.load(f)


def doc_tokens(df: pd.DataFrame, tok: dict) -> list[list[str]]:
    return [[t for line in tok[s] for t in line] for s in df.source_id]


def line_table(df: pd.DataFrame, tok: dict) -> pd.DataFrame:
    """Task B: one row per line. Lines the AI left identical to the source are dropped (team rule)."""
    rows = []
    for r in df.itertuples():
        skip = set(r.unchanged)
        for i, (text, lab) in enumerate(zip(r.lines, r.line_labels)):
            if i in skip:
                continue
            rows.append(dict(source_id=r.source_id, variant_type=r.variant_type, line_idx=i,
                             text=text, tokens=tok[r.source_id][i], y=int(lab),
                             n_lines=len(r.lines)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- scoring
def scores(y, pred, prob=None) -> dict:
    out = {"Macro-F1": f1_score(y, pred, average="macro"),
           "Accuracy": accuracy_score(y, pred)}
    if prob is not None:
        out["AUROC"] = roc_auc_score(y, prob)
    return out


def per_type_auc(df: pd.DataFrame, score) -> dict:
    """AUROC of human vs each AI type separately (how separable each rewrite type is)."""
    s = np.asarray(score)
    h = (df.variant_type == "human").values
    out = {}
    for t in TYPES[1:]:
        m = h | (df.variant_type == t).values
        out[f"AUROC_{t}"] = roc_auc_score((df.variant_type[m] == t).astype(int), s[m])
    return out


def nb_score(nb, X):
    """log P(AI|x) - log P(human|x). predict_proba saturates to exactly 0/1 on long documents
    (hundreds of thousands of features), which creates ties and breaks AUROC, so we rank by the log ratio."""
    jl = nb.predict_joint_log_proba(X)
    return jl[:, 1] - jl[:, 0]


def per_type_rate(df: pd.DataFrame, pred) -> dict:
    """Share of documents of each type predicted as AI (for human: the false-positive rate)."""
    s = pd.Series(np.asarray(pred), index=df.index)
    return {f"AI판정률_{t}": s[df.variant_type == t].mean() for t in TYPES}


# ---------------------------------------------------------------- lecture metrics (07_feature_selection)
def entropy_terms(p):
    p = np.asarray(p, dtype=float)
    out = np.zeros_like(p)
    m = p > 0
    out[m] = -p[m] * np.log10(p[m])
    return out


def class_counts(X, y):
    """X: documents x terms, presence (0/1). y: 1 = Pos (AI), 0 = Neg (human)."""
    X = (X > 0).astype(np.int8) if hasattr(X, "multiply") else (np.asarray(X) > 0)
    N_pos_w = np.asarray(X[y == 1].sum(axis=0)).ravel().astype(float)
    N_neg_w = np.asarray(X[y == 0].sum(axis=0)).ravel().astype(float)
    return dict(N_pos=float((y == 1).sum()), N_neg=float((y == 0).sum()),
                N_pos_w=N_pos_w, N_neg_w=N_neg_w)


def lecture_metrics(C) -> pd.DataFrame:
    """DF, AccR, IG, chi2, BNS exactly as in 07_feature_selection (metrics_1_to_4 / metrics_8_to_10)."""
    N_pos, N_neg, N_pos_w, N_neg_w = C["N_pos"], C["N_neg"], C["N_pos_w"], C["N_neg_w"]
    N = N_pos + N_neg
    N_w = N_pos_w + N_neg_w
    N_pos_nw, N_neg_nw = N_pos - N_pos_w, N_neg - N_neg_w
    with np.errstate(divide="ignore", invalid="ignore"):
        DF = N_w
        AccR = np.abs(N_pos_w / N_pos - N_neg_w / N_neg)
        P_w, P_nw = N_w / N, 1 - N_w / N
        E_absent = entropy_terms(N_pos / N) + entropy_terms(N_neg / N)
        E_given = (P_w * (entropy_terms(N_pos_w / N_w) + entropy_terms(N_neg_w / N_w))
                   + P_nw * (entropy_terms(N_pos_nw / (N - N_w)) + entropy_terms(N_neg_nw / (N - N_w))))
        IG = E_absent - np.nan_to_num(E_given)
        num = N * ((N_pos_w / N) * (N_neg_nw / N) - (N_neg_w / N) * (N_pos_nw / N)) ** 2
        den = P_w * P_nw * (N_pos / N) * (N_neg / N)
        chi2 = np.where(den > 0, num / den, 0.0)
        tpr = np.clip(N_pos_w / N_pos, 0.0005, 0.9995)
        fpr = np.clip(N_neg_w / N_neg, 0.0005, 0.9995)
        BNS = np.abs(norm.ppf(tpr) - norm.ppf(fpr))
        direction = np.where(N_pos_w / N_pos >= N_neg_w / N_neg, "AI", "human")
    return pd.DataFrame({"DF": DF, "AccR": AccR, "IG": IG, "chi2": chi2, "BNS": BNS,
                         "rate_AI": N_pos_w / N_pos, "rate_human": N_neg_w / N_neg,
                         "more_in": direction})


def identity(x):
    return x


def save_pickle(obj, name):
    with open(CACHE / name, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(name):
    with open(CACHE / name, "rb") as f:
        return pickle.load(f)
