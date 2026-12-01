"""Shared helpers for Minseo's PLCM line-level AI detection experiments.

Everything that must be identical across experiments lives here:
- data download and loading (same Drive files and columns as experiments/jaemin)
- flattening articles into a line table (one row per line, in CSV line order)
- leave-one-out "difference from article mean" features
- per-article line shuffling (used for the shuffled-context test)
- Kiwi morpheme cache (shared by 03, 04, 05)
- threshold selection on validation and the evaluation metrics
"""
import csv
import json
import os
import pickle
import subprocess

import numpy as np
import pandas as pd

csv.field_size_limit(10**9)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("PLCM_DATA", os.path.join(HERE, "data"))
OUT_DIR = os.environ.get("PLCM_OUT", os.path.join(HERE, "runs"))
RESULTS_DIR = os.path.join(HERE, "results")
SPLITS = ("train", "validation", "test")
DRIVE_IDS = {"train": "161S2yEVWt9pDvX6v9fTbLBjhg_lyVXMl",                 # D0
             "validation": "1RdhPHjXfBz6Vf9p1ibpWKcIPYLEnOcCa",            # T1 validation
             "test": "1wmnC8NCQ30Zl_RzawHql6dOVlXnW8k-3",                  # T1 test
             # final protocol (docs/Protocol.md): DATASET/New_test_dataset on the team Drive
             "train_D1": "1ltcY5YiFqdDlhtLHJPFFxY3FgoLDUSUz",             # D1 = D0 + layout-mixed full articles
             "layout_validation": "1wcrz9SvERA8riuP5BSknUZTvuiOd3j_B",     # T2 validation
             "layout_test": "1U8obuaykMThMN2noCzbUBoUBspl44wN_"}           # T2 test
LAYOUTS = ("contig3", "scatter3", "single1", "contig5")
SHUFFLE_SEED = 20261120


def out_path(*parts):
    p = os.path.join(OUT_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# ---------------------------------------------------------------- data

def download(names=SPLITS):
    """Download split CSVs from the team Drive if they are missing (default: D0 train, T1 validation, T1 test).

    Other names: "train_D1", "layout_validation", "layout_test". All files share the same columns, so
    load_articles(name) reads any of them.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    for s in names:
        i = DRIVE_IDS[s]
        p = os.path.join(DATA_DIR, f"plcm_v8_{s}.csv")
        if not os.path.exists(p):
            url = f"https://drive.usercontent.google.com/download?id={i}&export=download&confirm=t"
            subprocess.run(["curl", "-sL", url, "-o", p], check=True)


def load_articles(split):
    """Return a list of article dicts: lines, labels, unchanged set, kind, model."""
    path = os.path.join(DATA_DIR, f"plcm_v8_{split}.csv")
    arts = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            lines = r["text"].split("\n")
            labels = json.loads(r["line_labels"])
            assert len(lines) == len(labels), "line count and label count differ"
            arts.append(dict(lines=lines, labels=labels,
                             unchanged=set(json.loads(r["unchanged_ai_line_indices"])),
                             kind=r["variant_type"], model=r["generator_model_id"]))
    return arts


def line_table(arts):
    """One row per line in CSV order.

    Columns: doc, pos, n, y, kind, model, unchanged, text, plus two position flags used only for diagnostics:
      adj_ai   human line with an AI line directly before or after it
      ai_edge  AI line with a human line directly before or after it (edge of an AI span)
    """
    rows = []
    for d, a in enumerate(arts):
        lab = a["labels"]; n = len(lab)
        for k, (t, y) in enumerate(zip(a["lines"], lab)):
            nb = [lab[j] for j in (k - 1, k + 1) if 0 <= j < n]
            adj_ai = int(y == 0 and 1 in nb)
            ai_edge = int(y == 1 and 0 in nb)
            rows.append((d, k, n, int(y), a["kind"], a["model"], int(k in a["unchanged"]), t, adj_ai, ai_edge))
    return pd.DataFrame(rows, columns=["doc", "pos", "n", "y", "kind", "model", "unchanged", "text",
                                       "adj_ai", "ai_edge"])


# ---------------------------------------------------------------- features

def add_article_diff(df, cols, doc_col="doc"):
    """For each column c add c_diff = value minus the mean of the OTHER lines in the same article.

    Leave-one-out mean, so a line does not dilute its own comparison. Single-line articles get 0.
    """
    g = df.groupby(doc_col)
    diffs = {}
    for c in cols:
        s = g[c].transform("sum")
        n = g[c].transform("count")
        loo = (s - df[c]) / (n - 1).where(n > 1)
        diffs[c + "_diff"] = (df[c] - loo).fillna(0.0)
    return pd.concat([df, pd.DataFrame(diffs, index=df.index)], axis=1)


def shuffle_perms(arts, seed=SHUFFLE_SEED):
    """One fixed random line order per article (same order for every experiment)."""
    return [np.random.default_rng(seed + d).permutation(len(a["lines"])) for d, a in enumerate(arts)]


def unshuffle(values_in_shuffled_order, perm):
    """Map per-line values computed on shuffled lines back to the original line order."""
    out = np.empty(len(perm), dtype=float)
    out[perm] = values_in_shuffled_order
    return out


# ---------------------------------------------------------------- Kiwi morphemes

def kiwi_tokens(split, arts=None):
    """List (per line, CSV order) of [(form, tag), ...]. Cached as a pickle under OUT_DIR."""
    p = out_path("kiwi", f"tokens_{split}.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    from kiwipiepy import Kiwi
    kiwi = Kiwi()
    arts = arts if arts is not None else load_articles(split)
    texts = [t for a in arts for t in a["lines"]]
    toks = [[(t.form, t.tag.split("-")[0]) for t in r] for r in kiwi.tokenize(texts)]
    with open(p, "wb") as f:
        pickle.dump(toks, f)
    return toks


# ---------------------------------------------------------------- evaluation

def f1_auc(y, s, th):
    """AI-line F1 at threshold th and AUROC (same formulas as experiments/jaemin)."""
    y = np.asarray(y, float); s = np.asarray(s, float)
    p = s >= th
    tp = (y * p).sum()
    f1 = 2 * tp / (y.sum() + p.sum()) if (y.sum() + p.sum()) else 0.0
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)) if 0 < n1 < len(y) else float("nan")
    return float(f1), float(auc)


def pick_threshold(y, s):
    """Threshold with the best AI-line F1 among 197 quantiles (1%..99%) of the given scores."""
    cands = np.quantile(s, np.linspace(0.01, 0.99, 197))
    return float(max(cands, key=lambda t: f1_auc(y, s, t)[0]))


def metrics(df, s, th):
    """Overall, per-type and per-generator metrics for line scores s (aligned with df rows)."""
    s = np.asarray(s, float)
    y = df["y"].to_numpy(float)

    def block(mask):
        yy, ss = y[mask], s[mask]
        p = ss >= th
        tp, fp, fn = (yy * p).sum(), ((1 - yy) * p).sum(), (yy * ~p).sum()
        f1, auc = f1_auc(yy, ss, th)
        return dict(f1=round(f1, 4) if yy.sum() else None,
                    precision=round(float(tp / (tp + fp)), 4) if tp + fp else None,
                    recall=round(float(tp / (tp + fn)), 4) if tp + fn else None,
                    auroc=None if np.isnan(auc) else round(auc, 4),
                    lines=int(mask.sum()))

    res = dict(threshold=round(th, 6), overall=block(np.ones(len(y), bool)))
    hm = (df["kind"] == "human").to_numpy()
    res["human_fp_rate"] = round(float((s[hm] >= th).mean()), 4) if hm.any() else None
    res["by_kind"] = {k: block((df["kind"] == k).to_numpy()) for k in sorted(df["kind"].unique())}
    res["by_model"] = {m: block(((df["model"] == m) & (df["kind"] != "human")).to_numpy())
                       for m in sorted(df.loc[df["kind"] != "human", "model"].unique())}

    # diagnostics on partial-rewrite articles (front / middle / end), where human and AI lines meet
    part = df["kind"].isin(["front", "middle", "end"]).to_numpy()
    pred = s >= th
    rate = lambda m: round(float(pred[m].mean()), 4) if m.any() else None
    human, ai = (df["y"] == 0).to_numpy(), (df["y"] == 1).to_numpy()
    adj, edge = (df["adj_ai"] == 1).to_numpy(), (df["ai_edge"] == 1).to_numpy()
    res["diagnostics"] = dict(
        adj_human_fp_rate=rate(part & human & adj),      # human line right next to an AI span, called AI
        far_human_fp_rate=rate(part & human & ~adj),     # other human lines in the same kind of article
        ai_edge_recall=rate(part & ai & edge),           # AI line at the edge of its span, found
        ai_inner_recall=rate(part & ai & ~edge))         # AI line with AI lines on both sides, found
    return res


# ---------------------------------------------------------------- ELECTRA runs

def electra_runs():
    """Every finished ELECTRA run under OUT_DIR, read from its report.json.

    Returns dicts with: name, dir, context, lr, ctx_dropout, adj_weight, shuffle_ctx, val_f1, report.
    Older folders have no ctx_dropout / adj_weight / shuffle_ctx in their args, so the defaults (0, 1, 0)
    are filled in. Runs with the same settings keep the newest one.
    """
    runs = {}
    if not os.path.isdir(OUT_DIR):
        return []
    for name in sorted(os.listdir(OUT_DIR)):
        p = os.path.join(OUT_DIR, name, "report.json")
        if not (name.startswith("electra_") and os.path.exists(p)):
            continue
        with open(p, encoding="utf-8") as f:
            rep = json.load(f)
        a = rep["args"]
        key = (a["context"], float(a["lr"]), float(a.get("ctx_dropout", 0.0)), float(a.get("adj_weight", 1.0)),
               int(a.get("shuffle_ctx", 0)))
        info = dict(name=name, dir=os.path.join(OUT_DIR, name), context=key[0], lr=key[1], ctx_dropout=key[2],
                    adj_weight=key[3], shuffle_ctx=key[4], val_f1=rep["validation"]["f1"], report=rep,
                    mtime=os.path.getmtime(p))
        if key not in runs or info["mtime"] > runs[key]["mtime"]:
            runs[key] = info
    return list(runs.values())


def best_electra_run(context, ctx_dropout=0.0, adj_weight=1.0, shuffle_ctx=0):
    """Run with the highest validation F1 among runs with these settings (any learning rate), or None."""
    cands = [r for r in electra_runs() if r["context"] == context and r["ctx_dropout"] == ctx_dropout
             and r["adj_weight"] == adj_weight and r["shuffle_ctx"] == shuffle_ctx]
    return max(cands, key=lambda r: r["val_f1"]) if cands else None
