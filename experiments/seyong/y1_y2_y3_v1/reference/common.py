"""Helpers for the Y1~Y3 experiments (PLCM v8, Team 9).

Course references
- Week 3  : Okt morphological analysis (01_text_preprocessing, 03_bag_of_words §6)
- Week 10 : Naive Bayes / k-NN (09_naive_bayes_and_knn)
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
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


def per_type_rate(df: pd.DataFrame, pred) -> dict:
    """Share of documents of each type predicted as AI (for human: the false-positive rate)."""
    s = pd.Series(np.asarray(pred), index=df.index)
    return {f"AI판정률_{t}": s[df.variant_type == t].mean() for t in TYPES}


def identity(x):
    return x


def save_pickle(obj, name):
    with open(CACHE / name, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(name):
    with open(CACHE / name, "rb") as f:
        return pickle.load(f)
