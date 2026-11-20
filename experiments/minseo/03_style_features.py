"""Style features per line from Kiwi morphemes (CPU).

Groups of features:
  surface  characters, eojeol count, mean eojeol length, space ratio, commas, quotes, digits
  pos      share of each POS tag among the line's morphemes (Sejong-style tags from Kiwi)
  posbi    share of each POS-tag bigram (only bigrams seen at least --min_bigram times in validation;
           chosen without labels)
  lexical  morpheme type-token ratio, proper-noun share (NNP), number share (SN)
Every feature also gets a "_diff" version: value minus the mean of the other lines in the article.
Output: $PLCM_OUT/style/features_{validation,test}.csv, one row per line in CSV order.
Usage: python 03_style_features.py
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd

import common

ap = argparse.ArgumentParser()
ap.add_argument("--min_bigram", type=int, default=50)
args = ap.parse_args()

TAGS = ["NNG", "NNP", "NNB", "NR", "NP", "VV", "VA", "VX", "VCP", "VCN", "MM", "MAG", "MAJ", "IC",
        "JKS", "JKC", "JKG", "JKO", "JKB", "JKV", "JKQ", "JX", "JC", "EP", "EF", "EC", "ETN", "ETM",
        "XPN", "XSN", "XSV", "XSA", "XR", "SF", "SP", "SS", "SE", "SO", "SW", "SL", "SH", "SN"]


def line_features(text, toks, bigrams):
    tags = [t for _, t in toks]
    n = max(len(tags), 1)
    ej = text.split()
    f = {"st_chars": len(text), "st_eojeol": len(ej),
         "st_eojeol_len": np.mean([len(e) for e in ej]) if ej else 0.0,
         "st_space_ratio": text.count(" ") / max(len(text), 1),
         "st_commas": text.count(","), "st_quotes": sum(text.count(q) for q in "\"'“”‘’"),
         "st_digit_ratio": sum(c.isdigit() for c in text) / max(len(text), 1),
         "st_ttr": len(set(toks)) / n}
    c = Counter(tags)
    for t in TAGS:
        f[f"pos_{t}"] = c[t] / n
    bc = Counter(zip(tags[:-1], tags[1:]))
    nb = max(len(tags) - 1, 1)
    for b in bigrams:
        f[f"posbi_{b[0]}_{b[1]}"] = bc[b] / nb
    return f


common.download()
arts = {s: common.load_articles(s) for s in ("validation", "test")}
toks = {s: common.kiwi_tokens(s, arts[s]) for s in arts}

# bigram vocabulary from validation tag sequences only (no labels involved)
cnt = Counter()
for line in toks["validation"]:
    tags = [t for _, t in line]
    cnt.update(zip(tags[:-1], tags[1:]))
bigrams = sorted(b for b, v in cnt.items() if v >= args.min_bigram)
print("POS bigrams kept:", len(bigrams), flush=True)

for s in arts:
    df = common.line_table(arts[s])
    feats = pd.DataFrame([line_features(t, k, bigrams) for t, k in zip(df["text"], toks[s])])
    feats["doc"] = df["doc"].to_numpy()
    feats = common.add_article_diff(feats, [c for c in feats.columns if c != "doc"]).drop(columns="doc")
    feats.to_csv(common.out_path("style", f"features_{s}.csv"), index=False)
    print(s, feats.shape, flush=True)
