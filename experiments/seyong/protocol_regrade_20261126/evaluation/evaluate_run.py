"""Shared evaluation of one run (Protocol.md section 4). numpy only, CPU.

A run folder holds per-line scores in CSV line order:
  val_scores.npy, test_scores.npy                    T1 (plcm_v8_validation.csv / plcm_v8_test.csv)
  val_layout_scores.npy, test_layout_scores.npy      T2 (layout/plcm_v8_layout_{validation,test}.csv), optional
Scores may be probabilities (all in [0, 1]) or log-odds such as an NB log P(AI) - log P(human); F1, threshold and
AUROC use them as given, and only the HMM step converts probabilities to log-odds.
The threshold is the best AI-line F1 on T1 validation (197 quantile candidates) and is reused unchanged for T1 test
and for T2. The same is done after HMM post-processing, whose temperature and threshold are also chosen on T1
validation (transition probabilities counted on train labels). Results go to <run>/metrics.json.
Usage: python evaluate_run.py RUN_DIR DATA_DIR
  DATA_DIR holds plcm_v8_{train,validation,test}.csv and layout/plcm_v8_layout_{validation,test}.csv
"""
import csv, json, os, sys
import numpy as np

csv.field_size_limit(10**9)
run, data = sys.argv[1:3]
S = np.array([1.0, 0.8, 0.5, 0.0])
logit = lambda p: np.log(p / (1 - p))


def load(path, scores=None):
    arts, k = [], 0
    for r in csv.DictReader(open(path, encoding="utf-8-sig", newline="")):
        y = np.array(json.loads(r["line_labels"]), float); a = {"kind": r["variant_type"], "model": r["generator_model_id"], "y": y}
        if scores is not None:
            a["s"] = scores[k:k + len(y)].astype(float); k += len(y)
        arts.append(a)
    if scores is not None:
        assert k == len(scores), f"{path}: {k} lines in CSV vs {len(scores)} scores"
    return arts


def f1(y, p):
    return float(2 * (y * p).sum() / (y.sum() + p.sum())) if y.sum() + p.sum() else 0.0


def auroc(y, s):
    # average ranks for tied scores (same as sklearn roc_auc_score), so the result does not depend on row order
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]; n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))) if 0 < n1 < len(y) else None


def best_threshold(y, s):
    return max((f1(y, (s >= t).astype(float)), float(t)) for t in np.quantile(s, np.linspace(0.01, 0.99, 197)))


# ---------------------------------------------------------------- HMM (same as postprocess_line_scores.py)
train = load(os.path.join(data, "plcm_v8_train.csv"))
pi1 = float(np.mean([a["y"][0] for a in train])); c = np.zeros((2, 2))
for a in train:
    yy = a["y"].astype(int)
    for u, v in zip(yy[:-1], yy[1:]):
        c[u, v] += 1
A = c / c.sum(1, keepdims=True); prior = float(np.mean(np.concatenate([a["y"] for a in train])))


def hmm(s, T):
    z = logit(np.clip(s, 1e-6, 1 - 1e-6)) if IS_PROB else np.clip(s, -30, 30)
    e1 = np.exp(T * z - logit(prior)); e = np.stack([np.ones_like(s), e1], 1); e /= e.sum(1, keepdims=True)
    n = len(s); f = np.zeros((n, 2)); b = np.ones((n, 2))
    f[0] = np.array([1 - pi1, pi1]) * e[0]; f[0] /= f[0].sum()
    for i in range(1, n):
        f[i] = (f[i - 1] @ A) * e[i]; f[i] /= f[i].sum()
    for i in range(n - 2, -1, -1):
        b[i] = A @ (e[i + 1] * b[i + 1]); b[i] /= b[i].sum()
    post = f * b
    return post[:, 1] / post.sum(1)


# ---------------------------------------------------------------- metric bundle
def bundle(arts, key, th, layout=False):
    ys, ps, ss, kinds, adj, edge, span = [], [], [], [], [], [], {}
    for a in arts:
        y, s = a["y"], a[key]; p = (s >= th).astype(float); n = len(y)
        nb = [[y[j] for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)]
        ys.append(y); ps.append(p); ss.append(s); kinds += [a["kind"]] * n
        adj += [y[i] == 0 and 1 in nb[i] for i in range(n)]; edge += [y[i] == 1 and 0 in nb[i] for i in range(n)]
        if not layout:
            sc = (np.mean([S[min(int((1 - p[i:i + 3]).sum()), 3)] for i in range(0, n, 3)]) if a["kind"] == "full"
                  else S[min(int((y * (1 - p)).sum() + ((1 - y) * p).sum()), 3)])
            span.setdefault(a["kind"], []).append(sc); span.setdefault("all", []).append(sc)
    y, p, s, kinds, adj, edge = (np.concatenate(ys), np.concatenate(ps), np.concatenate(ss), np.array(kinds),
                                 np.array(adj), np.array(edge))
    rnd = lambda v: None if v is None else round(float(v), 4)
    rate = lambda m: rnd(p[m].mean()) if m.any() else None
    groups = sorted(set(kinds) - {"human"})
    out = {"f1": rnd(f1(y, p)), "auroc": rnd(auroc(y, s)), "precision": rnd((y * p).sum() / max(p.sum(), 1)),
           "recall": rnd((y * p).sum() / y.sum()),
           "f1_by_kind": {k: rnd(f1(y[kinds == k], p[kinds == k])) for k in groups},
           "auroc_by_kind": {k: rnd(auroc(y[kinds == k], s[kinds == k])) for k in groups}}
    part = np.isin(kinds, ["front", "middle", "end"]) if not layout else np.ones(len(y), bool)
    hum, ai = y == 0, y == 1
    out["boundary"] = {"adj_human_fp": rate(part & hum & adj), "far_human_fp": rate(part & hum & ~adj),
                       "edge_recall": rate(part & ai & edge), "inner_recall": rate(part & ai & ~edge)}
    if not layout:
        out["human_article_fp"] = rate(kinds == "human")
        out["span_score"] = {k: rnd(np.mean(v)) for k, v in span.items()}
    else:
        out["drop_contig3_minus_scatter3"] = rnd(out["f1_by_kind"]["contig3"] - out["f1_by_kind"]["scatter3"])
    return out


def scores(name):
    p = os.path.join(run, name)
    return np.load(p) if os.path.exists(p) else None


val = load(os.path.join(data, "plcm_v8_validation.csv"), scores("val_scores.npy"))
test = load(os.path.join(data, "plcm_v8_test.csv"), scores("test_scores.npy"))
IS_PROB = all(0 <= a["s"].min() and a["s"].max() <= 1 for a in val + test)
layout = {}
for split in ("validation", "test"):
    sc = scores(f"{'val' if split == 'validation' else 'test'}_layout_scores.npy")
    if sc is not None:
        layout[split] = load(os.path.join(data, "layout", f"plcm_v8_layout_{split}.csv"), sc)

yv = np.concatenate([a["y"] for a in val])
f_raw, th = best_threshold(yv, np.concatenate([a["s"] for a in val]))
grid = {}
for T in (0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5):
    for a in val:
        a["h"] = hmm(a["s"], T)
    grid[T] = best_threshold(yv, np.concatenate([a["h"] for a in val]))
T = max(grid, key=lambda t: grid[t][0]); th_h = grid[T][1]
for arts in [val, test] + list(layout.values()):
    for a in arts:
        a["h"] = hmm(a["s"], T)

res = {"run": os.path.basename(os.path.normpath(run)),
       "threshold_T1_validation": round(th, 6),
       "raw": {"T1_validation": bundle(val, "s", th), "T1_test": bundle(test, "s", th)},
       "hmm": {"temperature": T, "threshold": round(th_h, 6), "T1_validation": bundle(val, "h", th_h), "T1_test": bundle(test, "h", th_h)},
       "hmm_parameters_from_train": {"start_ai": round(pi1, 4), "transition": np.round(A, 4).tolist(), "ai_prior": round(prior, 4)}}
for split, arts in layout.items():
    res["raw"][f"T2_{split}"] = bundle(arts, "s", th, layout=True)
    res["hmm"][f"T2_{split}"] = bundle(arts, "h", th_h, layout=True)
json.dump(res, open(os.path.join(run, "metrics.json"), "w"), indent=1)
r, h = res["raw"], res["hmm"]
print(f"{res['run']}: T1 test F1 {r['T1_test']['f1']} AUROC {r['T1_test']['auroc']} | HMM(T={T}) {h['T1_test']['f1']}"
      + (f" | T2 test contig3 {r['T2_test']['f1_by_kind']['contig3']} scatter3 {r['T2_test']['f1_by_kind']['scatter3']}"
         if "T2_test" in r else " | no T2 scores"))
