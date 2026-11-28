"""Build the layout-controlled sets (T2) and the augmented training data (D1) of Protocol.md.

Source: the full-rewrite articles of each split, whose AI lines are aligned 1:1 with the original article
(same line count, every aligned pair has character similarity >= 0.3). Only lines that the generator actually
changed are used as AI lines; every other line is the original human line.

T2 (validation, test): every eligible article appears once in each layout, so layouts can be compared pairwise.
  contig3   3 consecutive AI lines
  scatter3  3 AI lines with at least 2 human lines between any two of them
  single1   1 AI line
  contig5   5 consecutive AI lines
  AI lines are interior lines (never the first or last line of the article).
D1 (train): plcm_v8_train.csv plus AUG_PER_ARTICLE new articles per eligible train full article, each with 1-5 AI
  lines placed either consecutively or apart (no two adjacent), anywhere in the article.

Usage: python build_layout_sets.py PLAN_CSV SPLIT_DIR OUT_DIR
  PLAN_CSV  mask_plan_10000_v8_review14.csv (has clean_body = the original article)
  SPLIT_DIR folder with plcm_v8_{train,validation,test}.csv
Outputs (contain article text; keep them on the team Drive, not in Git):
  plcm_v8_layout_validation.csv, plcm_v8_layout_test.csv, plcm_v8_train_D1.csv, layout_build_report.json
"""
import csv, difflib, json, os, random, sys

csv.field_size_limit(10**9)
plan_csv, split_dir, out_dir = sys.argv[1:4]
SEED, MIN_SIM, AUG_PER_ARTICLE = 20261123, 0.3, 2
os.makedirs(out_dir, exist_ok=True)
rows = {s: list(csv.DictReader(open(os.path.join(split_dir, f"plcm_v8_{s}.csv"), encoding="utf-8-sig", newline="")))
        for s in ("train", "validation", "test")}
full_ids = {r["source_id"] for s in rows for r in rows[s] if r["variant_type"] == "full"}
orig = {r["source_id"]: r["clean_body"].split("\n")
        for r in csv.DictReader(open(plan_csv, encoding="utf-8-sig", newline="")) if r["source_id"] in full_ids}


def aligned(r):
    """(original lines, AI lines, indices of changed lines) for an eligible full article, else None."""
    o, g = orig[r["source_id"]], r["text"].split("\n")
    if len(o) != len(g) or min(difflib.SequenceMatcher(None, a, b).ratio() for a, b in zip(o, g)) < MIN_SIM:
        return None
    return o, g, [k for k in range(len(o)) if o[k] != g[k]]


def runs_of(changed, length, lo, hi):
    """Start positions of `length` consecutive changed lines inside [lo, hi]."""
    c = set(changed)
    return [s for s in range(lo, hi - length + 2) if all(k in c for k in range(s, s + length))]


def apart(cands, n, gap, rng):
    """n positions from cands with pairwise distance >= gap, or None."""
    for _ in range(2000):
        p = sorted(rng.sample(cands, n))
        if all(b - a >= gap for a, b in zip(p, p[1:])):
            return p
    return None


def make(r, o, g, pos, kind):
    pos = set(pos); L = len(o)
    return {"source_id": r["source_id"], "variant_type": kind, "text": "\n".join(g[k] if k in pos else o[k] for k in range(L)),
            "line_labels": json.dumps([int(k in pos) for k in range(L)]), "num_lines": L, "ai_line_count": len(pos),
            "unchanged_ai_line_indices": "[]", "generator_model_id": r["generator_model_id"], "ai_positions": json.dumps(sorted(pos))}


report, rng = {}, random.Random(SEED)
for split in ("validation", "test"):
    out, skipped = [], 0
    for r in rows[split]:
        if r["variant_type"] != "full":
            continue
        a = aligned(r)
        if a is None:
            skipped += 1; continue
        o, g, ch = a; L = len(o); inner = [k for k in ch if 0 < k < L - 1]
        c3, c5 = runs_of(inner, 3, 1, L - 2), runs_of(inner, 5, 1, L - 2)
        sc = apart(inner, 3, 3, rng) if len(inner) >= 3 else None
        if not (c3 and c5 and sc and inner):
            skipped += 1; continue
        s3, s5 = rng.choice(c3), rng.choice(c5)
        lay = {"contig3": range(s3, s3 + 3), "scatter3": sc, "single1": [rng.choice(inner)], "contig5": range(s5, s5 + 5)}
        out += [make(r, o, g, p, k) for k, p in lay.items()]
    path = os.path.join(out_dir, f"plcm_v8_layout_{split}.csv")
    w = csv.DictWriter(open(path, "w", encoding="utf-8-sig", newline=""), fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    report[f"T2_{split}"] = {"articles": len(out) // 4, "skipped_full_articles": skipped, "rows": len(out),
                             "lines": sum(x["num_lines"] for x in out)}

# D1: original train + augmented articles
aug, skipped = [], 0
for r in rows["train"]:
    if r["variant_type"] != "full":
        continue
    a = aligned(r)
    if a is None:
        skipped += 1; continue
    o, g, ch = a
    for j in range(AUG_PER_ARTICLE):
        n = rng.randint(1, 5)
        if rng.random() < 0.5:
            st = runs_of(ch, n, 0, len(o) - 1)
            pos = range(s, s + n) if st and (s := rng.choice(st)) is not None else None
        else:
            pos = apart(ch, n, 2, rng) if len(ch) >= n else None
        if pos is None:
            continue
        aug.append(make(r, o, g, pos, f"aug_{'contig' if isinstance(pos, range) else 'apart'}{n}"))
base_cols = list(rows["train"][0])
d1 = [dict(x) for x in rows["train"]] + [{c: x.get(c, "") for c in base_cols} for x in aug]
path = os.path.join(out_dir, "plcm_v8_train_D1.csv")
w = csv.DictWriter(open(path, "w", encoding="utf-8-sig", newline=""), fieldnames=base_cols); w.writeheader(); w.writerows(d1)
lab = [l for x in d1 for l in json.loads(x["line_labels"])]
report["D1_train"] = {"original_articles": len(rows["train"]), "augmented_articles": len(aug), "skipped_full_articles": skipped,
                      "total_articles": len(d1), "ai_line_ratio": round(sum(lab) / len(lab), 4),
                      "augmented_kinds": {k: sum(x["variant_type"] == k for x in aug) for k in sorted({x["variant_type"] for x in aug})}}
report["settings"] = {"seed": SEED, "min_aligned_similarity": MIN_SIM, "aug_per_article": AUG_PER_ARTICLE}
json.dump(report, open(os.path.join(out_dir, "layout_build_report.json"), "w"), indent=1)
print(json.dumps(report, indent=1))
