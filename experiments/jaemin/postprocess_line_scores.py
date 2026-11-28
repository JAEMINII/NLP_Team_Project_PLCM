"""Choose a post-processing of per-line AI scores on validation, then apply it once to test.

Methods (none assumes the AI span is exactly 3 lines):
  raw       threshold only
  smooth    s'_i = (1-2a) s_i + a (s_{i-1} + s_{i+1})   (edge lines use the available neighbour)
  center    logit(s_i) - b * median_article(logit(s))    (removes article-level score offset)
  hmm       2-state forward-backward posterior; start/transition probabilities counted on train labels,
            emission odds = (model odds)^T / prior odds; then a threshold
Every method's parameters and threshold are picked by validation AI-line F1. Test is evaluated only for
the method that wins on validation (plus raw, as the reference).
Usage: python postprocess_line_scores.py TRAIN_CSV VAL_CSV TEST_CSV VAL_SCORES TEST_SCORES OUT_JSON
"""
import csv, json, sys
import numpy as np

csv.field_size_limit(10**9)
tr_csv, va_csv, te_csv, va_npy, te_npy, out_json = sys.argv[1:7]
S = np.array([1.0, 0.8, 0.5, 0.0])


def load(path, scores=None):
    arts, k = [], 0
    for r in csv.DictReader(open(path, encoding="utf-8-sig", newline="")):
        y = np.array(json.loads(r["line_labels"]), float); n = len(y)
        a = {"kind": r["variant_type"], "model": r["generator_model_id"], "y": y}
        if scores is not None:
            a["s"] = np.clip(scores[k:k + n].astype(float), 1e-6, 1 - 1e-6); k += n
        arts.append(a)
    if scores is not None:
        assert k == len(scores), (k, len(scores))
    return arts


train = load(tr_csv)
val = load(va_csv, np.load(va_npy))
test = load(te_csv, np.load(te_npy))

# HMM parameters from train labels
pi1 = np.mean([a["y"][0] for a in train])
c = np.zeros((2, 2))
for a in train:
    y = a["y"].astype(int)
    for u, v in zip(y[:-1], y[1:]):
        c[u, v] += 1
A = c / c.sum(1, keepdims=True)
prior = np.mean(np.concatenate([a["y"] for a in train]))
logit = lambda p: np.log(p / (1 - p))


def hmm_posterior(s, T):
    e1 = np.exp(T * logit(s) - logit(prior)); e = np.stack([np.ones_like(s), e1], 1)  # relative emission
    e = e / e.sum(1, keepdims=True)
    n = len(s); f = np.zeros((n, 2)); b = np.ones((n, 2))
    f[0] = np.array([1 - pi1, pi1]) * e[0]; f[0] /= f[0].sum()
    for i in range(1, n):
        f[i] = (f[i - 1] @ A) * e[i]; f[i] /= f[i].sum()
    for i in range(n - 2, -1, -1):
        b[i] = A @ (e[i + 1] * b[i + 1]); b[i] /= b[i].sum()
    post = f * b
    return post[:, 1] / post.sum(1)


def transform(a, method, p):
    s = a["s"]
    if method == "raw":
        return s
    if method == "smooth":
        left = np.r_[s[1], s[:-1]]; right = np.r_[s[1:], s[-2]]
        return (1 - 2 * p) * s + p * (left + right)
    if method == "center":
        z = logit(s); return z - p * np.median(z)
    if method == "hmm":
        return hmm_posterior(s, p)


GRID = {"raw": [None], "smooth": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45], "center": [0.25, 0.5, 0.75, 1.0],
        "hmm": [0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5]}


def f1(y, p):
    tp = (y * p).sum(); return float(2 * tp / (y.sum() + p.sum())) if y.sum() + p.sum() else 0.0


def best_threshold(y, s):
    qs = np.quantile(s, np.linspace(0.01, 0.99, 197))
    return max(((f1(y, (s >= t).astype(float)), float(t)) for t in qs))


def metrics(arts, method, p, th):
    ys, ps, ss, kinds, models, span = [], [], [], [], [], {}
    for a in arts:
        s = transform(a, method, p); pr = (s >= th).astype(float)
        ys.append(a["y"]); ps.append(pr); ss.append(s); kinds += [a["kind"]] * len(s); models += [a["model"]] * len(s)
        if a["kind"] == "full":
            sc = np.mean([S[min(int((1 - pr[c_:c_ + 3]).sum()), 3)] for c_ in range(0, len(pr), 3)])
        else:
            sc = S[min(int((a["y"] * (1 - pr)).sum() + ((1 - a["y"]) * pr).sum()), 3)]
        span.setdefault(a["kind"], []).append(sc); span.setdefault("all", []).append(sc)
    y, pr, s, kinds = np.concatenate(ys), np.concatenate(ps), np.concatenate(ss), np.array(kinds)
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = y.sum()
    tp = (y * pr).sum()
    out = {"f1_ai": round(f1(y, pr), 4), "precision_ai": round(float(tp / pr.sum()), 4), "recall_ai": round(float(tp / n1), 4),
           "auroc": round(float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))), 4),
           "span_score": {k: round(float(np.mean(v)), 4) for k, v in span.items()},
           "f1_by_variant": {k: round(f1(y[kinds == k], pr[kinds == k]), 4) for k in ("front", "middle", "end", "full")},
           "human_article_fp_rate": round(float(pr[kinds == "human"].mean()), 4)}
    return out


yv = np.concatenate([a["y"] for a in val])
val_results, best = {}, None
for method, grid in GRID.items():
    for p in grid:
        sv = np.concatenate([transform(a, method, p) for a in val])
        f, th = best_threshold(yv, sv)
        val_results[f"{method}:{p}"] = {"val_f1": round(f, 4), "threshold": th}
        if method != "raw" and (best is None or f > best[0]):
            best = (f, method, p, th)
raw_th = val_results["raw:None"]["threshold"]
out = {"hmm_parameters_from_train": {"start_ai": round(float(pi1), 4), "transition": np.round(A, 4).tolist(), "ai_prior": round(float(prior), 4)},
       "validation_grid": val_results,
       "chosen_on_validation": {"method": best[1], "param": best[2], "threshold": best[3], "val_f1": round(best[0], 4)},
       "validation_raw": metrics(val, "raw", None, raw_th),
       "validation_chosen": metrics(val, best[1], best[2], best[3]),
       "test_raw": metrics(test, "raw", None, raw_th),
       "test_chosen": metrics(test, best[1], best[2], best[3])}
json.dump(out, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("chosen_on_validation", "test_raw", "test_chosen")}, ensure_ascii=False, indent=1))
