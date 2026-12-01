"""Common evaluation script for the final protocol (docs/Protocol.md, section 4 and 5). CPU only, no model.

Input: one run folder holding the line scores of a model, in the line order of the original CSVs:
  val_scores.npy           T1 validation  (plcm_v8_validation.csv)
  test_scores.npy          T1 test        (plcm_v8_test.csv)
  val_layout_scores.npy    T2 validation  (plcm_v8_layout_validation.csv)   optional
  test_layout_scores.npy   T2 test        (plcm_v8_layout_test.csv)         optional
A higher score means "more likely an AI line". Any monotone score works (probability, logit, ...).

What it computes (definitions are the ones in common.py, the same as in experiments/jaemin):
  threshold   the value with the best AI-line F1 among 197 quantiles (1%..99%) of the T1 VALIDATION scores.
              The same threshold is used for T1 test and for both T2 sets; nothing is chosen on test or T2.
  T1          AI-line F1, precision, recall, AUROC over all lines (micro), per-type F1
              (front / middle / end / full), human-article false-positive rate, F1 per generator, and the
              boundary metrics on partial-rewrite articles: false-positive rate of human lines next to an
              AI line / of other human lines, recall of AI lines at the edge of their span / inside it.
  T2          for each layout (contig3, scatter3, single1, contig5): F1, precision, recall, AUROC, plus the
              false-positive rate of human lines next to an AI line; and the contiguity drop
              F1(contig3) - F1(scatter3), on validation and on test.
Output: <run>/metrics.json, and a short summary printed.
Usage:  python eval_protocol.py --run "$PLCM_OUT/koelectra-small_line_D0_s1"
        (data CSVs are read from $PLCM_DATA and downloaded from the team Drive when missing)
"""
import argparse
import json
import os

import numpy as np

import common

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="run folder with the score files")
args = ap.parse_args()

FILES = {"T1_validation": ("val_scores.npy", "validation"),
         "T1_test": ("test_scores.npy", "test"),
         "T2_validation": ("val_layout_scores.npy", "layout_validation"),
         "T2_test": ("test_layout_scores.npy", "layout_test")}


def load_scores(key):
    """(line table, scores) for one set, or None when the score file is missing."""
    fname, split = FILES[key]
    p = os.path.join(args.run, fname)
    if not os.path.exists(p):
        return None
    common.download((split,))
    df = common.line_table(common.load_articles(split))
    s = np.load(p).astype(float).ravel()
    if len(s) != len(df):
        raise SystemExit(f"{fname}: {len(s)} scores but {len(df)} lines in plcm_v8_{split}.csv")
    return df, s


def block(df, s, th, mask):
    """F1 / precision / recall / AUROC / line count on the lines selected by mask."""
    y, sc = df["y"].to_numpy(float)[mask], s[mask]
    p = sc >= th
    tp, fp, fn = (y * p).sum(), ((1 - y) * p).sum(), (y * ~p).sum()
    f1, auc = common.f1_auc(y, sc, th)
    r4 = lambda v: round(float(v), 4)
    return dict(f1=r4(f1) if y.sum() else None,
                precision=r4(tp / (tp + fp)) if tp + fp else None,
                recall=r4(tp / (tp + fn)) if tp + fn else None,
                auroc=None if np.isnan(auc) else r4(auc),
                lines=int(mask.sum()), ai_lines=int(y.sum()))


def layout_metrics(df, s, th):
    """Per-layout metrics on a T2 set and the contig3 - scatter3 F1 drop."""
    out = {}
    pred = s >= th
    for lay in common.LAYOUTS:
        m = (df["kind"] == lay).to_numpy()
        if not m.any():
            continue
        res = block(df, s, th, m)
        adj = m & (df["y"] == 0).to_numpy() & (df["adj_ai"] == 1).to_numpy()
        res["adj_human_fp_rate"] = round(float(pred[adj].mean()), 4) if adj.any() else None
        out[lay] = res
    f = lambda lay: out.get(lay, {}).get("f1")
    out["contig3_minus_scatter3_f1"] = (round(f("contig3") - f("scatter3"), 4)
                                        if f("contig3") is not None and f("scatter3") is not None else None)
    return out


sets = {k: load_scores(k) for k in FILES}
if sets["T1_validation"] is None or sets["T1_test"] is None:
    raise SystemExit("val_scores.npy and test_scores.npy are required (the threshold comes from T1 validation)")
dv, sv = sets["T1_validation"]
th = common.pick_threshold(dv["y"].to_numpy(), sv)

metrics = dict(run=os.path.basename(os.path.normpath(args.run)), threshold=round(th, 6),
               threshold_rule="best AI-line F1 among 197 quantiles of the T1 validation scores",
               T1_validation=common.metrics(dv, sv, th)["overall"],
               T1_test=common.metrics(*sets["T1_test"], th))
for key in ("T2_validation", "T2_test"):
    if sets[key] is not None:
        metrics[key] = layout_metrics(*sets[key], th)
missing = [FILES[k][0] for k, v in sets.items() if v is None]
if missing:
    metrics["missing_score_files"] = missing

with open(os.path.join(args.run, "metrics.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=1, ensure_ascii=False)

# ---------------------------------------------------------------- summary
t = metrics["T1_test"]; o = t["overall"]; d = t["diagnostics"]
pct = lambda v: "-" if v is None else f"{100 * v:.1f}%"
num = lambda v: "-" if v is None else f"{v:.3f}"
print(f"[{metrics['run']}] threshold {th:.4f} (from T1 validation, F1 {metrics['T1_validation']['f1']})")
print(f"T1 test   F1 {num(o['f1'])}  AUROC {num(o['auroc'])}  human FP {pct(t['human_fp_rate'])}  "
      f"adj FP {pct(d['adj_human_fp_rate'])}  edge recall {pct(d['ai_edge_recall'])}  "
      + "  ".join(f"{k} {num(v['f1'])}" for k, v in t["by_kind"].items() if k != "human"))
for key in ("T2_validation", "T2_test"):
    if key in metrics:
        m = metrics[key]
        print(f"{key:13} " + "  ".join(f"{lay} F1 {num(m[lay]['f1'])}" for lay in common.LAYOUTS if lay in m)
              + f"  | contig3-scatter3 {num(m['contig3_minus_scatter3_f1'])}")
if missing:
    print("missing:", ", ".join(missing))
