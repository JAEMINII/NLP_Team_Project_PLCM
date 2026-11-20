"""Morpheme 3-gram language models for human lines and AI lines (CPU, no external LM library).

Tokens are Kiwi morphemes written as "form/tag". Two models are trained on TRAIN lines only:
  human LM on human lines, AI LM on AI lines (identical-to-original AI lines left out).
Smoothing: interpolated Kneser-Ney with a fixed discount D (default 0.75), backed off to a
continuation unigram mixed with a small uniform share so unseen words never get probability 0.
Tokens seen fewer than --min_count times in train become <unk>.

Per validation/test line:
  ng_h_logppl, ng_a_logppl  log perplexity under the human LM / AI LM
  ng_llr                    mean per-token log P(AI LM) - log P(human LM)  (Naive-Bayes style log ratio)
plus the "_diff" version of each (value minus the mean of the other lines in the article).
Output: $PLCM_OUT/ngram/features_{validation,test}.csv
Usage: python 05_ngram_lm.py
"""
import argparse
import math
from collections import Counter, defaultdict

import pandas as pd

import common

ap = argparse.ArgumentParser()
ap.add_argument("--D", type=float, default=0.75)
ap.add_argument("--min_count", type=int, default=2)
args = ap.parse_args()
BOS, EOS, UNK = "<s>", "</s>", "<unk>"


class KneserNeyTrigram:
    def __init__(self, sentences, D):
        self.D = D
        self.c3 = Counter()
        for s in sentences:
            s = [BOS, BOS] + s + [EOS]
            self.c3.update(zip(s, s[1:], s[2:]))
        # trigram level: counts per context (u, v) and number of distinct followers
        self.c_uv = Counter(); self.n_uv = Counter()
        # bigram level uses continuation counts: in how many distinct contexts u does (v, w) appear
        self.cc_vw = Counter()
        for (u, v, w), c in self.c3.items():
            self.c_uv[(u, v)] += c; self.n_uv[(u, v)] += 1; self.cc_vw[(v, w)] += 1
        self.cc_v = Counter(); self.n_v = Counter(); self.cc_w = Counter()
        for (v, w), c in self.cc_vw.items():
            self.cc_v[v] += c; self.n_v[v] += 1; self.cc_w[w] += 1
        self.n_bigram_types = len(self.cc_vw)
        self.V = len(self.cc_w) + 1

    def p_uni(self, w):
        return 0.99 * self.cc_w[w] / self.n_bigram_types + 0.01 / self.V

    def p_bi(self, v, w):
        d = self.cc_v[v]
        if d == 0:
            return self.p_uni(w)
        return max(self.cc_vw[(v, w)] - self.D, 0) / d + self.D * self.n_v[v] / d * self.p_uni(w)

    def p(self, u, v, w):
        d = self.c_uv[(u, v)]
        if d == 0:
            return self.p_bi(v, w)
        return max(self.c3[(u, v, w)] - self.D, 0) / d + self.D * self.n_uv[(u, v)] / d * self.p_bi(v, w)

    def token_logprobs(self, s):
        s = [BOS, BOS] + s + [EOS]
        return [math.log(self.p(u, v, w)) for u, v, w in zip(s, s[1:], s[2:])]


common.download()
arts = {s: common.load_articles(s) for s in common.SPLITS}
toks = {s: [[f"{w}/{t}" for w, t in line] for line in common.kiwi_tokens(s, arts[s])] for s in common.SPLITS}

df_tr = common.line_table(arts["train"])
freq = Counter(t for line in toks["train"] for t in line)
vocab = {t for t, c in freq.items() if c >= args.min_count}
norm = lambda line: [t if t in vocab else UNK for t in line]
human = [norm(l) for l, y in zip(toks["train"], df_tr["y"]) if y == 0]
ai = [norm(l) for l, y, u in zip(toks["train"], df_tr["y"], df_tr["unchanged"]) if y == 1 and u == 0]
lm_h, lm_a = KneserNeyTrigram(human, args.D), KneserNeyTrigram(ai, args.D)
print(f"human LM: {len(human)} lines, AI LM: {len(ai)} lines, vocab {len(vocab)}", flush=True)

for s in ("validation", "test"):
    rows = []
    for line in toks[s]:
        line = norm(line)
        lh, la = lm_h.token_logprobs(line), lm_a.token_logprobs(line)
        n = len(lh)
        rows.append((-sum(lh) / n, -sum(la) / n, (sum(la) - sum(lh)) / n))
    feats = pd.DataFrame(rows, columns=["ng_h_logppl", "ng_a_logppl", "ng_llr"])
    feats["doc"] = common.line_table(arts[s])["doc"].to_numpy()
    feats = common.add_article_diff(feats, ["ng_h_logppl", "ng_a_logppl", "ng_llr"]).drop(columns="doc")
    feats.to_csv(common.out_path("ngram", f"features_{s}.csv"), index=False)
    print(s, feats.shape, flush=True)
