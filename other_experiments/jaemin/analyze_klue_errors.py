"""Error analysis of the KLUE-RoBERTa line classifier on the PLCM v8 test split.

Inputs: plcm_v8_test.csv (team Drive DATASET folder; not in the repo), the per-line test scores saved by
the Colab run (klue_roberta_test_scores.npy, same line order as the CSV), the run report (threshold),
and optionally the master mask plan (original text, to measure how much each AI line changed).
Usage: python analyze_klue_errors.py TEST_CSV [MASK_PLAN_CSV]
Writes klue_roberta_analysis.json next to this script.
"""
import csv, difflib, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

csv.field_size_limit(10**9)
HERE = Path(__file__).resolve().parent
scores = np.load(HERE / "klue_roberta_test_scores.npy")
TH = json.load(open(HERE / "klue_roberta_report.json", encoding="utf-8"))["threshold"]
arts = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig", newline="")))
plan = {}
if len(sys.argv) > 2:
    plan = {r["source_id"]: r for r in csv.DictReader(open(sys.argv[2], encoding="utf-8-sig", newline=""))}
QUOTE = re.compile(r'[“"]')
DIGIT = re.compile(r"\d")

rows = []  # one dict per line
k = 0
for a in arts:
    L = a["text"].split("\n"); Y = json.loads(a["line_labels"]); n = len(L)
    U = set(json.loads(a["unchanged_ai_line_indices"]))
    ai_idx = [i for i, y in enumerate(Y) if y]
    orig = plan[a["source_id"]]["clean_body"].split("\n") if plan else None
    for i, (line, y) in enumerate(zip(L, Y)):
        s = float(scores[k]); k += 1
        dist = min((abs(i - j) for j in ai_idx), default=None) if a["variant_type"] in ("front", "middle", "end") else None
        sim = None
        if y and orig is not None and len(orig) == n:
            sim = difflib.SequenceMatcher(None, line, orig[i], autojunk=False).ratio()
        rows.append(dict(sid=a["source_id"], kind=a["variant_type"], model=a["generator_model_id"], i=i, n=n, y=y,
                         s=s, p=int(s >= TH), dist=dist, unchanged=i in U, length=len(line),
                         quote=bool(QUOTE.search(line)), digit=bool(DIGIT.search(line)), sim=sim,
                         len_bin=a["length_bin"]))
assert k == len(scores)


def prf(rs):
    tp = sum(r["y"] and r["p"] for r in rs); fp = sum((not r["y"]) and r["p"] for r in rs)
    fn = sum(r["y"] and not r["p"] for r in rs); n = len(rs)
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return {"lines": n, "f1_ai": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0,
            "precision_ai": round(pr, 4), "recall_ai": round(rc, 4)}


def rate(rs, cond):
    rs = list(rs); return {"lines": len(rs), "rate": round(sum(cond(r) for r in rs) / len(rs), 4) if rs else None}


out = {"threshold": TH}
# 1) generator x variant F1 (partial/full articles of that generator only)
gv = defaultdict(dict)
for m in sorted({r["model"] for r in rows if r["model"] != "human"}):
    for v in ("front", "middle", "end", "full"):
        gv[m][v] = prf([r for r in rows if r["model"] == m and r["kind"] == v])["f1_ai"]
out["f1_by_generator_x_variant"] = gv

# 2) false positives on human lines inside partial articles, by distance to the AI span
fp_dist = {}
for d in (1, 2, 3):
    fp_dist[str(d)] = rate([r for r in rows if r["dist"] == d and not r["y"]], lambda r: r["p"])
fp_dist["4+"] = rate([r for r in rows if r["dist"] is not None and r["dist"] >= 4 and not r["y"]], lambda r: r["p"])
fp_dist["human_articles"] = rate([r for r in rows if r["kind"] == "human"], lambda r: r["p"])
out["false_positive_rate_by_distance_to_ai_span"] = fp_dist
fp_lines = [r for r in rows if not r["y"] and r["p"]]
out["false_positive_share"] = {
    "adjacent_to_span(dist=1)": round(sum(r["dist"] == 1 for r in fp_lines) / len(fp_lines), 4),
    "elsewhere_in_partial(dist>=2)": round(sum(r["dist"] is not None and r["dist"] >= 2 for r in fp_lines) / len(fp_lines), 4),
    "in_human_articles": round(sum(r["kind"] == "human" for r in fp_lines) / len(fp_lines), 4),
    "total_false_positive_lines": len(fp_lines)}

# 3) human-line false positives by line features (all human-written lines)
hum = [r for r in rows if not r["y"]]
q = np.quantile([r["length"] for r in hum], [0.25, 0.5, 0.75])
out["human_line_fp_rate_by_feature"] = {
    "first_line": rate([r for r in hum if r["i"] == 0], lambda r: r["p"]),
    "last_line": rate([r for r in hum if r["i"] == r["n"] - 1], lambda r: r["p"]),
    "other_lines": rate([r for r in hum if 0 < r["i"] < r["n"] - 1], lambda r: r["p"]),
    "with_quote": rate([r for r in hum if r["quote"]], lambda r: r["p"]),
    "without_quote": rate([r for r in hum if not r["quote"]], lambda r: r["p"]),
    f"short(<{q[0]:.0f} chars)": rate([r for r in hum if r["length"] < q[0]], lambda r: r["p"]),
    f"long(>={q[2]:.0f} chars)": rate([r for r in hum if r["length"] >= q[2]], lambda r: r["p"]),
}

# 4) misses on AI lines: by how much the line changed, unchanged lines, quotes
ai = [r for r in rows if r["y"]]
miss = lambda r: not r["p"]
by_sim = {}
for lo, hi, name in ((0, .6, "sim<0.6"), (.6, .8, "0.6-0.8"), (.8, .95, "0.8-0.95"), (.95, 1.01, ">=0.95")):
    by_sim[name] = rate([r for r in ai if r["sim"] is not None and lo <= r["sim"] < hi], miss)
out["ai_line_miss_rate_by_similarity_to_original"] = by_sim
out["ai_line_miss_rate_by_feature"] = {
    "unchanged_from_original": rate([r for r in ai if r["unchanged"]], miss),
    "changed": rate([r for r in ai if not r["unchanged"]], miss),
    "with_quote": rate([r for r in ai if r["quote"]], miss),
    "without_quote": rate([r for r in ai if not r["quote"]], miss),
}
out["ai_line_mean_similarity_by_generator"] = {
    m: round(float(np.mean([r["sim"] for r in ai if r["model"] == m and r["sim"] is not None])), 4)
    for m in sorted({r["model"] for r in ai})} if plan else None

# 5) article length
out["f1_by_length_bin"] = {b: prf([r for r in rows if r["len_bin"] == b]) for b in sorted({r["len_bin"] for r in rows})}

# 6) span structure in partial articles: predicted runs, and a 3-line window decoding (uses the fixed-span prior)
runs, hit, win_rows = [], 0, []
by_art = defaultdict(list)
for r in rows:
    by_art[r["sid"]].append(r)
for sid, rs in by_art.items():
    if rs[0]["kind"] not in ("front", "middle", "end"):
        continue
    cur = 0
    for r in rs + [{"p": 0}]:
        if r["p"]: cur += 1
        elif cur: runs.append(cur); cur = 0
    s = np.array([r["s"] for r in rs]); best = int(np.argmax([s[j:j + 3].sum() for j in range(len(s) - 2)]))
    true = [r["i"] for r in rs if r["y"]][0]
    hit += best == true
    for r in rs:
        win_rows.append({**r, "p": int(best <= r["i"] < best + 3)})
runs = np.array(runs)
out["partial_articles_predicted_runs"] = {"mean_run_length": round(float(runs.mean()), 3),
                                          "share_len_1": round(float((runs == 1).mean()), 4),
                                          "share_len_3": round(float((runs == 3).mean()), 4),
                                          "share_len_4plus": round(float((runs >= 4).mean()), 4)}
n_partial = sum(1 for rs in by_art.values() if rs[0]["kind"] in ("front", "middle", "end"))
out["three_line_window_decoding_partial_only"] = {
    "exact_span_hit_rate": round(hit / n_partial, 4),
    "line_metrics": prf(win_rows),
    "threshold_metrics_same_articles": prf([r for r in rows if r["kind"] in ("front", "middle", "end")]),
    "note": "picks the 3 consecutive lines with the highest score sum; relies on the fixed 3-line span, so it is an upper-bound style check, not a fair model"}

(HERE / "klue_roberta_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
