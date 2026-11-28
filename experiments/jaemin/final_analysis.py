"""Analyses of the final experiments (numpy + csv only, CPU). Run after the training runs and evaluate_run.py.

  summary   RUNS OUT                      table of every run's metrics.json, seed mean +- sd per setting
  holdout   RUNS DATA OUT                 experiment D: provider held out from training, evaluated on that provider
  fusion    RUNS DATA LINE_RUN ART_RUN    experiment F: logistic-regression fusion of line-only and article scores
            + line length / position; writes a new run folder <RUNS>/fusion_line_article (then use evaluate_run.py)
  language  RUNS DATA ART_RUN OUT         experiment E: what distinguishes AI lines (statistics, log-odds words,
            connectives) and where the article model fails
  perturb_build DATA OUT                  experiment I: perturbed copies of the test set (connectives, marker words,
            punctuation removed; line order shuffled); score them with klue_roberta_article.py --perturb_dir OUT
  perturb_eval  RUNS PDIR RUN OUT         experiment I: F1 / AUROC of RUN on each perturbed test set
  feature_model DATA OUT                  experiment J: logistic regression on hand-made line features, forward selection
  editdist  DATA PLAN_CSV RUNS RUN OUT    experiment K: recall of AI lines by similarity to the original line
            (PLAN_CSV = mask_plan_10000_v8_review14.csv with clean_body; contains article text, not in Git)
DATA holds plcm_v8_{train,validation,test}.csv and layout/plcm_v8_layout_{validation,test}.csv.
Thresholds are always chosen on validation (best AI-line F1 over 197 quantiles) and reused unchanged on test.
"""
import csv, glob, json, os, re, sys
from collections import Counter
import numpy as np

csv.field_size_limit(10**9)
PROVIDERS = {"openai": "GPT (OpenAI)", "anthropic": "Claude (Anthropic)", "google": "Gemini (Google)"}


def load(path):
    arts = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig", newline="")):
        arts.append(dict(lines=r["text"].split("\n"), y=np.array(json.loads(r["line_labels"]), float),
                         unchanged=set(json.loads(r["unchanged_ai_line_indices"] or "[]")), kind=r["variant_type"],
                         provider=r.get("generator_provider", "").lower(), model=r["generator_model_id"]))
    return arts


def split_scores(arts, s):
    out, k = [], 0
    for a in arts:
        out.append(s[k:k + len(a["y"])]); k += len(a["y"])
    assert k == len(s)
    return out


def f1(y, p):
    return float(2 * (y * p).sum() / (y.sum() + p.sum())) if y.sum() + p.sum() else 0.0


def auroc(y, s):
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]; n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))) if 0 < n1 < len(y) else None


def best_threshold(y, s):
    return max((f1(y, (s >= t).astype(float)), float(t)) for t in np.quantile(s, np.linspace(0.01, 0.99, 197)))[1]


def md_table(head, rows):
    fmt = lambda v: "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows])


# ---------------------------------------------------------------- summary
def summary(runs, out):
    rows, groups = [], {}
    for p in sorted(glob.glob(os.path.join(runs, "*", "metrics.json"))):
        name = os.path.basename(os.path.dirname(p)); m = json.load(open(p)); r = m["raw"]
        t2 = r.get("T2_test", {}).get("f1_by_kind", {})
        v = [r["T1_test"]["f1"], r["T1_test"]["auroc"], r["T1_test"]["f1_by_kind"].get("middle"),
             r["T1_test"].get("human_article_fp"), t2.get("contig3"), t2.get("scatter3"), m["hmm"]["T1_test"]["f1"]]
        rows.append([name] + v); groups.setdefault(re.sub(r"_s\d+$", "", name), []).append(v)
    head = ["run", "T1 F1", "AUROC", "middle F1", "human FP", "T2 contig3", "T2 scatter3", "HMM F1"]
    agg = []
    for g, vs in groups.items():
        a = np.array([[np.nan if x is None else x for x in v] for v in vs], float)
        agg.append([g, len(vs)] + [f"{np.nanmean(c):.3f} ± {np.nanstd(c):.3f}" if len(vs) > 1 else f"{np.nanmean(c):.3f}"
                                   for c in a.T])
    text = ("## All runs (test)\n\n" + md_table(head, rows) + "\n\n## Per setting (seed mean ± sd)\n\n"
            + md_table(["setting", "seeds"] + head[1:], agg) + "\n")
    os.makedirs(out, exist_ok=True); open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write(text)
    print(text)


# ---------------------------------------------------------------- holdout (experiment D)
def holdout(runs, data, out, base="klue-roberta_article_D0_s1", pattern="klue-roberta_article_D0-no{}_s1"):
    val, test = load(os.path.join(data, "plcm_v8_validation.csv")), load(os.path.join(data, "plcm_v8_test.csv"))
    rows = []
    for p, label in PROVIDERS.items():
        res = []
        for run in (base, pattern.format(p)):
            d = os.path.join(runs, run)
            if not os.path.exists(os.path.join(d, "test_scores.npy")):
                res.append(None); continue
            sv = split_scores(val, np.load(os.path.join(d, "val_scores.npy")))
            st = split_scores(test, np.load(os.path.join(d, "test_scores.npy")))
            keep_v = [i for i, a in enumerate(val) if a["provider"] != p]           # threshold without the held-out provider
            th = best_threshold(np.concatenate([val[i]["y"] for i in keep_v]), np.concatenate([sv[i] for i in keep_v]))
            on = [i for i, a in enumerate(test) if a["provider"] == p]
            seen = [i for i, a in enumerate(test) if a["provider"] not in (p, "")]
            cat = lambda idx, src: np.concatenate([src[i] for i in idx])
            res.append((f1(cat(on, [a["y"] for a in test]), (cat(on, st) >= th).astype(float)),
                        auroc(cat(on, [a["y"] for a in test]), cat(on, st)),
                        f1(cat(seen, [a["y"] for a in test]), (cat(seen, st) >= th).astype(float))))
        b, h = res
        rows.append([label, b and b[0], h and h[0], (b[0] - h[0]) if b and h else None, b and b[1], h and h[1], h and h[2]])
    head = ["held-out provider", "F1 trained on all", "F1 provider unseen", "drop", "AUROC all", "AUROC unseen",
            "F1 on seen providers (unseen model)"]
    text = ("## Experiment D: unseen provider (test articles of that provider)\n\n" + md_table(head, rows)
            + "\n\nThresholds are chosen on validation without the held-out provider, for both models.\n")
    os.makedirs(out, exist_ok=True); open(os.path.join(out, "holdout.md"), "w", encoding="utf-8").write(text)
    print(text)


# ---------------------------------------------------------------- fusion (experiment F)
def features(arts, s_line, s_art):
    logit = lambda s: np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))
    X = []
    for a, sl, sa in zip(arts, s_line, s_art):
        n = len(a["lines"])
        for k, line in enumerate(a["lines"]):
            X.append([logit(sl[k]), logit(sa[k]), np.log1p(len(line)), k / max(n - 1, 1), float(k in (0, n - 1))])
    return np.array(X)


def fit_lr(X, y, l2=1e-2, iters=50):
    Xb = np.c_[np.ones(len(X)), X]; w = np.zeros(Xb.shape[1])
    for _ in range(iters):   # Newton steps (few features)
        p = 1 / (1 + np.exp(-Xb @ w)); g = Xb.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        w -= np.linalg.solve(H, g)
    return w


def predict_lr(w, X):
    return 1 / (1 + np.exp(-(np.c_[np.ones(len(X)), X] @ w)))


def fusion(runs, data, line_run, art_run, folds=5, seed=20261125):
    sets = {"val": "plcm_v8_validation.csv", "test": "plcm_v8_test.csv",
            "val_layout": "layout/plcm_v8_layout_validation.csv", "test_layout": "layout/plcm_v8_layout_test.csv"}
    X, Y, A = {}, {}, {}
    for k, f in sets.items():
        pl, pa = os.path.join(runs, line_run, f"{k}_scores.npy"), os.path.join(runs, art_run, f"{k}_scores.npy")
        if not (os.path.exists(pl) and os.path.exists(pa)):
            continue
        A[k] = load(os.path.join(data, f))
        X[k] = features(A[k], split_scores(A[k], np.load(pl)), split_scores(A[k], np.load(pa)))
        Y[k] = np.concatenate([a["y"] for a in A[k]])
    mu, sd = X["val"].mean(0), X["val"].std(0) + 1e-9
    Z = {k: (x - mu) / sd for k, x in X.items()}
    # out-of-fold validation scores (folds by article), so the validation threshold is not chosen on fitted data
    art_id = np.concatenate([[i] * len(a["y"]) for i, a in enumerate(A["val"])])
    fold = np.random.RandomState(seed).permutation(len(A["val"]))[art_id] % folds
    oof = np.zeros(len(Y["val"]))
    for f in range(folds):
        oof[fold == f] = predict_lr(fit_lr(Z["val"][fold != f], Y["val"][fold != f]), Z["val"][fold == f])
    w = fit_lr(Z["val"], Y["val"])
    out = os.path.join(runs, "fusion_line_article"); os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "val_scores.npy"), oof)
    for k in Z:
        if k != "val":
            np.save(os.path.join(out, f"{k}_scores.npy"), predict_lr(w, Z[k]))
    names = ["intercept", "line-only logit", "article logit", "log line length", "relative position", "first/last line"]
    rep = {"line_run": line_run, "article_run": art_run, "fitted_on": "T1 validation (out-of-fold scores saved for val)",
           "weights_on_standardised_features": dict(zip(names, np.round(w, 4).tolist()))}
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


# ---------------------------------------------------------------- language (experiment E)
CONNECTIVES = ["또한", "이에", "이를 통해", "이를", "한편", "특히", "아울러", "이와 함께", "뿐만 아니라", "따라서", "다만",
               "그러나", "하지만", "이는", "이번", "앞서", "현재", "이어"]


def logodds(c_ai, c_h, min_count=30, a0=1000.0, top=15):
    """Log-odds ratio with an informative Dirichlet prior (Monroe et al. 2008); z-scores, AI-ward positive."""
    vocab = [w for w in set(c_ai) | set(c_h) if c_ai[w] + c_h[w] >= min_count]
    n, m = sum(c_ai.values()), sum(c_h.values()); tot = n + m
    z = {}
    for w in vocab:
        a = a0 * (c_ai[w] + c_h[w]) / tot
        d = np.log((c_ai[w] + a) / (n + a0 - c_ai[w] - a)) - np.log((c_h[w] + a) / (m + a0 - c_h[w] - a))
        z[w] = d / np.sqrt(1 / (c_ai[w] + a) + 1 / (c_h[w] + a))
    s = sorted(z, key=z.get)
    return [(w, z[w]) for w in s[::-1][:top]], [(w, z[w]) for w in s[:top]]


def line_stats(lines):
    L = np.array([len(l) for l in lines], float)
    has = lambda pat: float(np.mean([bool(re.search(pat, l)) for l in lines])) if lines else None
    return [len(lines), float(L.mean()), float(np.median(L)), float(np.mean([l.count(" ") + 1 for l in lines])),
            float(np.mean([l.count(",") for l in lines])), has(r"[\"“”]"), has(r"\d"), has(r"[()]")]


def language(runs, data, art_run, out):
    train, test = load(os.path.join(data, "plcm_v8_train.csv")), load(os.path.join(data, "plcm_v8_test.csv"))
    # human articles vs full rewrites: both cover every line position of an article (partial rewrites would mix
    # position effects such as lead lines or quotation lines into the comparison)
    human = [l for a in train if a["kind"] == "human" for l in a["lines"]]
    ai = {}
    for a in train:
        if a["kind"] == "full":
            for k, l in enumerate(a["lines"]):
                if k not in a["unchanged"]:
                    ai.setdefault(a["model"], []).append(l)
    ai_all = [l for v in ai.values() for l in v]
    head = ["lines", "group", "mean chars", "median chars", "words", "commas", "has quote", "has digit", "has ( )"]
    rows = [[n, "human"] + line_stats(human)[1:] for n in [len(human)]]
    rows += [[len(ai_all), "AI (all)"] + line_stats(ai_all)[1:]]
    rows += [[len(v), m] + line_stats(v)[1:] for m, v in sorted(ai.items())]
    words = lambda ls: Counter(w.strip("\"“”'‘’.,()") for l in ls for w in l.split())
    last = lambda ls: Counter(l.split()[-1].strip("\"“”'‘’") for l in ls if l.split())
    ai_w, h_w = words(ai_all), words(human)
    up, down = logodds(ai_w, h_w)
    e_up, e_down = logodds(last(ai_all), last(human), min_count=20, top=10)
    conn = [[c, 1000 * np.mean([l.startswith(c) for l in human]), 1000 * np.mean([l.startswith(c) for l in ai_all])]
            + [1000 * np.mean([l.startswith(c) for l in ai[m]]) for m in sorted(ai)] for c in CONNECTIVES]
    per_model = {m: logodds(words(v), h_w, min_count=50, top=8)[0] for m, v in sorted(ai.items())}  # higher floor: small groups pick up topic words
    text = ["# Experiment E: what distinguishes AI-rewritten lines (train split)\n",
            "Human = every line of the human articles; AI = every line of the full rewrites (lines left identical to "
            "the original excluded). Both cover all line positions, so position effects do not enter the comparison.\n", "## Line statistics\n", md_table(head, rows),
            "\n## Words most typical of AI lines vs human lines (log-odds z-score, Monroe et al. 2008)\n",
            md_table(["AI-ward word", "z", "human-ward word", "z"], [[a[0], a[1], b[0], b[1]] for a, b in zip(up, down)]),
            "\n## Last word of the line (sentence ending)\n",
            md_table(["AI-ward ending", "z", "human-ward ending", "z"], [[a[0], a[1], b[0], b[1]] for a, b in zip(e_up, e_down)]),
            "\n## Lines starting with a connective (per 1,000 lines)\n",
            md_table(["connective", "human", "AI (all)"] + sorted(ai), conn),
            "\n## Most AI-ward words per generator\n",
            md_table(["generator", "top words (z)"], [[m, ", ".join(f"{w} ({z:.0f})" for w, z in v)] for m, v in per_model.items()])]
    # error analysis of the article model on test
    d = os.path.join(runs, art_run)
    if os.path.exists(os.path.join(d, "metrics.json")):
        th = json.load(open(os.path.join(d, "metrics.json")))["threshold_T1_validation"]
        st = split_scores(test, np.load(os.path.join(d, "test_scores.npy")))
        by_model = []
        for m in sorted({a["model"] for a in test} - {"human"}):
            idx = [i for i, a in enumerate(test) if a["model"] == m]
            y = np.concatenate([test[i]["y"] for i in idx]); s = np.concatenate([st[i] for i in idx])
            by_model.append([m, len(idx), f1(y, (s >= th).astype(float)), auroc(y, s)])
        ai_len = [(len(a["lines"][k]), st[i][k] >= th) for i, a in enumerate(test) for k in range(len(a["y"]))
                  if a["y"][k] == 1 and k not in a["unchanged"]]
        qs = np.quantile([x[0] for x in ai_len], [0.25, 0.5, 0.75])
        bins = [("short (< %d chars)" % qs[0], lambda n: n < qs[0]), ("medium", lambda n: qs[0] <= n < qs[2]),
                ("long (>= %d chars)" % qs[2], lambda n: n >= qs[2])]
        rec = [[b, sum(f(n) for n, _ in ai_len), float(np.mean([h for n, h in ai_len if f(n)]))] for b, f in bins]
        text += [f"\n## Errors of `{art_run}` on test (threshold {th:.3f} from validation)\n", "### F1 by generator\n",
                 md_table(["generator", "articles", "F1", "AUROC"], by_model),
                 "\n### Recall of AI lines by line length\n", md_table(["AI line length", "lines", "recall"], rec)]
    os.makedirs(out, exist_ok=True); open(os.path.join(out, "language.md"), "w", encoding="utf-8").write("\n".join(text) + "\n")
    print("\n".join(text))


# ---------------------------------------------------------------- input-removal test (experiment I)
STRIP = "\"“”'‘’.,()"


def marker_words(train, top=20):
    """AI-ward and human-ward words (log-odds z, train split only: human articles vs full rewrites)."""
    human = [l for a in train if a["kind"] == "human" for l in a["lines"]]
    ai = [l for a in train if a["kind"] == "full" for k, l in enumerate(a["lines"]) if k not in a["unchanged"]]
    words = lambda ls: Counter(w.strip(STRIP) for l in ls for w in l.split())
    up, down = logodds(words(ai), words(human), top=top)
    return [w for w, _ in up], [w for w, _ in down]


def perturb_build(data, out, seed=20261126):
    """Write perturbed copies of the test set (same lines and labels unless the line order is shuffled)."""
    train = load(os.path.join(data, "plcm_v8_train.csv"))
    ai_w, h_w = marker_words(train)
    conn = sorted(CONNECTIVES, key=len, reverse=True)
    drop_words = lambda ws: (lambda l: " ".join(w for w in l.split() if w.strip(STRIP) not in ws))

    def no_conn(l):
        for c in conn:
            if l.startswith(c + " ") or l.startswith(c + ","):
                return l[len(c):].lstrip(" ,")
        return l
    edits = {"no_connectives": no_conn, "drop_ai_words": drop_words(set(ai_w)), "drop_human_words": drop_words(set(h_w)),
             "drop_marker_words": drop_words(set(ai_w) | set(h_w)), "no_punctuation": lambda l: re.sub(r"[,\"“”'‘’()]", "", l)}
    rows = list(csv.DictReader(open(os.path.join(data, "plcm_v8_test.csv"), encoding="utf-8-sig", newline="")))
    os.makedirs(out, exist_ok=True); changed = {}
    for name, fn in edits.items():
        new, n_ch, n = [], 0, 0
        for r in rows:
            L = r["text"].split("\n"); E = [fn(l) for l in L]
            n_ch += sum(a != b for a, b in zip(L, E)); n += len(L)
            new.append(dict(r, text="\n".join(E)))
        changed[name] = round(n_ch / n, 4); write_rows(os.path.join(out, name + ".csv"), new)
    rng, new = np.random.RandomState(seed), []
    for r in rows:   # shuffle the line order inside each article; labels and unchanged indices follow their lines
        L, y = r["text"].split("\n"), json.loads(r["line_labels"]); U = set(json.loads(r["unchanged_ai_line_indices"] or "[]"))
        p = rng.permutation(len(L))
        new.append(dict(r, text="\n".join(L[i] for i in p), line_labels=json.dumps([y[i] for i in p]),
                        unchanged_ai_line_indices=json.dumps([j for j, i in enumerate(p) if i in U])))
    write_rows(os.path.join(out, "shuffle_lines.csv"), new); changed["shuffle_lines"] = 1.0
    rep = {"ai_ward_words": ai_w, "human_ward_words": h_w, "share_of_test_lines_changed": changed}
    json.dump(rep, open(os.path.join(out, "perturb_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def perturb_eval(runs, pdir, run, out):
    """F1 (validation threshold of the run, unchanged), AUROC and middle-article F1 on each perturbed test set."""
    d = os.path.join(runs, run); th = json.load(open(os.path.join(d, "metrics.json")))["threshold_T1_validation"]
    rep = json.load(open(os.path.join(pdir, "perturb_report.json"), encoding="utf-8"))
    sets = [("original test", None)] + [(n, n) for n in rep["share_of_test_lines_changed"]]
    rows, base = [], None
    for label, name in sets:
        arts = load(os.path.join(pdir, f"{name}.csv")) if name else None
        sp = os.path.join(d, f"perturb_{name}_scores.npy" if name else "test_scores.npy")
        if not os.path.exists(sp):
            continue
        if arts is None:   # original test: labels from any perturbed copy that keeps the line order
            arts = load(os.path.join(pdir, "no_punctuation.csv"))
        s = np.load(sp); y = np.concatenate([a["y"] for a in arts])
        mid = np.concatenate([np.ones(len(a["y"])) * (a["kind"] == "middle") for a in arts]).astype(bool)
        r = [f1(y, (s >= th).astype(float)), auroc(y, s), f1(y[mid], (s[mid] >= th).astype(float))]
        base = base or r
        rows.append([label, rep["share_of_test_lines_changed"].get(name, 0.0)] + r + [r[0] - base[0]])
    text = (f"## Experiment I: what the model relies on (`{run}`, test, threshold {th:.3f} from validation)\n\n"
            + md_table(["test input", "lines changed", "F1", "AUROC", "middle F1", "F1 change"], rows)
            + "\n\nRemoved AI-ward words: " + ", ".join(rep["ai_ward_words"])
            + "\n\nRemoved human-ward words: " + ", ".join(rep["human_ward_words"])
            + "\n\nThe marker words are chosen by log-odds only, so they include function words (이, 그, 등, 위한, ...). "
            "Dropping them removes more than style words and changes many lines (see 'lines changed').\n")
    os.makedirs(out, exist_ok=True); open(os.path.join(out, "perturb.md"), "w", encoding="utf-8").write(text)
    print(text)


# ---------------------------------------------------------------- interpretable feature model (experiment J)
def feature_model(data, out):
    """Logistic regression on hand-made line features; greedy forward selection of feature groups by validation AUROC."""
    S = {s: load(os.path.join(data, f"plcm_v8_{s}.csv")) for s in ("train", "validation", "test")}
    ai_w, h_w = marker_words(S["train"], top=15)
    human = [l for a in S["train"] if a["kind"] == "human" for l in a["lines"]]
    ai = [l for a in S["train"] if a["kind"] == "full" for k, l in enumerate(a["lines"]) if k not in a["unchanged"]]
    last = lambda ls: Counter(l.split()[-1].strip(STRIP) for l in ls if l.split())
    e_up, e_down = logodds(last(ai), last(human), min_count=20, top=10)
    e_ai, e_h = [w for w, _ in e_up], [w for w, _ in e_down]

    def line_feats(l):
        ws = [w.strip(STRIP) for w in l.split()]; end = l.split()[-1].strip(STRIP) if l.split() else ""
        return {"length": [np.log1p(len(l)), np.log1p(len(ws))],
                "punctuation": [l.count(","), float(bool(re.search(r"[\"“”]", l))), float(bool(re.search(r"\d", l))),
                                float(bool(re.search(r"[()]", l)))],
                "connective": [float(l.startswith(c)) for c in CONNECTIVES],
                "ending": [float(end == e) for e in e_ai + e_h],
                "marker words": [float(w in ws) for w in ai_w + h_w]}

    def feats(arts):
        X, y, keep = [], [], []
        for a in arts:
            F = [line_feats(l) for l in a["lines"]]; n = len(F)
            # article context: article mean of the line's marker-word and ending balance (AI-ward minus human-ward)
            bal = np.array([sum(f["marker words"][:len(ai_w)]) - sum(f["marker words"][len(ai_w):]) for f in F])
            ebal = np.array([sum(f["ending"][:len(e_ai)]) - sum(f["ending"][len(e_ai):]) for f in F])
            for k, f in enumerate(F):
                f["position"] = [k / max(n - 1, 1), float(k == 0), float(k == n - 1), np.log(n)]
                nb = [j for j in (k - 1, k + 1) if 0 <= j < n]
                f["article context"] = [bal.mean(), ebal.mean(), np.mean([bal[j] for j in nb]) if nb else 0.0]
                X.append(f); y.append(a["y"][k]); keep.append(k not in a["unchanged"])
        return X, np.array(y), np.array(keep)
    groups = ["length", "punctuation", "connective", "ending", "marker words", "position", "article context"]
    D = {s: feats(a) for s, a in S.items()}
    mat = lambda X, gs: np.array([[v for g in gs for v in f[g]] for f in X], float)

    def fit_eval(gs):
        Xtr = mat(D["train"][0], gs)[D["train"][2]]; ytr = D["train"][1][D["train"][2]]   # unchanged AI lines left out
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        w = fit_lr((Xtr - mu) / sd, ytr, l2=1.0)
        sv = predict_lr(w, (mat(D["validation"][0], gs) - mu) / sd); st = predict_lr(w, (mat(D["test"][0], gs) - mu) / sd)
        th = best_threshold(D["validation"][1], sv)
        return auroc(D["validation"][1], sv), f1(D["test"][1], (st >= th).astype(float)), auroc(D["test"][1], st), w
    chosen, rows = [], []
    while len(chosen) < len(groups):
        best = max((fit_eval(chosen + [g])[0], g) for g in groups if g not in chosen)[1]
        chosen.append(best); va, tf, ta, w = fit_eval(chosen)
        rows.append([len(chosen), "+ " + best, va, tf, ta])
    names = ([f"length: {n}" for n in ("log chars", "log words")] + [f"punct: {n}" for n in ("commas", "quote", "digit", "parens")]
             + [f"starts with {c}" for c in CONNECTIVES] + [f"ends with {e} (AI-ward)" for e in e_ai]
             + [f"ends with {e} (human-ward)" for e in e_h] + [f"word {w} (AI-ward)" for w in ai_w]
             + [f"word {w} (human-ward)" for w in h_w] + ["position: relative", "position: first line", "position: last line",
             "position: log article lines", "context: article word balance", "context: article ending balance",
             "context: neighbour word balance"])
    _, _, _, w = fit_eval(groups)   # weights of the full model, in the fixed group order above
    top = sorted(zip(names, w[1:]), key=lambda t: -abs(t[1]))[:15]
    text = ("## Experiment J: interpretable feature model (logistic regression, train split)\n\n"
            "Groups are added greedily by validation AUROC; test F1 uses the validation threshold.\n\n"
            + md_table(["step", "feature group added", "validation AUROC", "test F1", "test AUROC"], rows)
            + "\n\n### Largest weights of the full model (standardised features; positive = AI-ward)\n\n"
            + md_table(["feature", "weight"], [[n, float(v)] for n, v in top])
            + "\n\nOverlapping features share their weight and can get opposite signs (for example the word 말했다 and the"
            " ending 말했다.); read them together, and read weights by feature group rather than one by one.\n")
    os.makedirs(out, exist_ok=True); open(os.path.join(out, "features.md"), "w", encoding="utf-8").write(text)
    print(text)


# ---------------------------------------------------------------- AI line vs original line (experiment K)
def editdist(data, plan_csv, runs, run, out):
    """Recall of AI lines by character similarity to the original line they replaced (difflib ratio)."""
    import difflib
    test = load(os.path.join(data, "plcm_v8_test.csv"))
    ids = {r["source_id"] for r in csv.DictReader(open(os.path.join(data, "plcm_v8_test.csv"), encoding="utf-8-sig", newline=""))}
    src = [r["source_id"] for r in csv.DictReader(open(os.path.join(data, "plcm_v8_test.csv"), encoding="utf-8-sig", newline=""))]
    orig = {r["source_id"]: r["clean_body"].split("\n")
            for r in csv.DictReader(open(plan_csv, encoding="utf-8-sig", newline="")) if r["source_id"] in ids}
    d = os.path.join(runs, run); th = json.load(open(os.path.join(d, "metrics.json")))["threshold_T1_validation"]
    st = split_scores(test, np.load(os.path.join(d, "test_scores.npy")))
    bins = [(0, .5), (.5, .7), (.7, .85), (.85, .95), (.95, 1.01)]
    rows = []
    for kind in ("front", "middle", "end", "full"):
        rec = []
        for a, sid, s in zip(test, src, st):
            o = orig.get(sid)
            if a["kind"] != kind or o is None or len(o) != len(a["lines"]):
                continue
            rec += [(difflib.SequenceMatcher(None, a["lines"][k], o[k]).ratio(), s[k] >= th)
                    for k in range(len(o)) if a["y"][k] == 1 and k not in a["unchanged"]]
        sim, hit = np.array([r[0] for r in rec]), np.array([r[1] for r in rec], float)
        rows.append([kind, len(rec), float(hit.mean())] + [f"{hit[(sim >= lo) & (sim < hi)].mean():.3f} ({((sim >= lo) & (sim < hi)).mean():.0%})"
                                                         for lo, hi in bins])
    head = ["AI article type", "AI lines", "recall"] + [f"similarity {lo:.2f}-{min(hi, 1):.2f}" for lo, hi in bins]
    text = (f"## Experiment K: recall of AI lines by similarity to the original line (`{run}`, test)\n\n"
            "Cells: recall (share of that type's AI lines in the bin). Lines the generator left unchanged are excluded.\n\n"
            + md_table(head, rows) + "\n")
    os.makedirs(out, exist_ok=True); open(os.path.join(out, "editdist.md"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    {"summary": summary, "holdout": holdout, "fusion": fusion, "language": language, "perturb_build": perturb_build,
     "perturb_eval": perturb_eval, "feature_model": feature_model, "editdist": editdist}[cmd](*a)
