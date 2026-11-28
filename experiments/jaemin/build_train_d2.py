"""Build D2: a larger layout-augmented training set (Protocol.md round 2, after D1).

Source: train full-rewrite articles whose lines are aligned 1:1 with the original article (same rule as
build_layout_sets.py: same line count, every aligned pair has character similarity >= 0.3). Validation and test are
not touched, so the T2 sets stay unseen.
Per eligible article, AUG_PER_ARTICLE new articles, mixing original (human) and rewritten (AI) lines:
  splice_contig n   n consecutive AI lines in the original article (n = 1..6)
  splice_apart n    n AI lines, no two adjacent, in the original article (n = 1..6)
  revert n          the AI full article with n lines put back to the original human line (n = 1..4); counters the
                    "every neighbour is AI" signal that full articles teach
AI lines are always lines the generator actually changed. In revert articles, AI lines identical to the original are
listed in unchanged_ai_line_indices (label 1, zero training weight, as in the original data). Duplicate layouts of
the same article are skipped.
D2 = plcm_v8_train.csv + augmented articles. D1 (2 per article, splice only) is unchanged.

Usage: python build_train_d2.py PLAN_CSV SPLIT_DIR OUT_DIR
Output (contains article text; keep it off Git): OUT_DIR/plcm_v8_train_D2.csv, OUT_DIR/d2_build_report.json
"""
import csv, difflib, json, os, random, sys
from collections import Counter

csv.field_size_limit(10**9)
plan_csv, split_dir, out_dir = sys.argv[1:4]
SEED, MIN_SIM, AUG_PER_ARTICLE = 20261125, 0.3, 6
KINDS = ["splice_contig", "splice_contig", "splice_apart", "splice_apart", "revert", "revert"]  # one cycle per article
rng = random.Random(SEED)
train = list(csv.DictReader(open(os.path.join(split_dir, "plcm_v8_train.csv"), encoding="utf-8-sig", newline="")))
full = [r for r in train if r["variant_type"] == "full"]
ids = {r["source_id"] for r in full}
orig = {r["source_id"]: r["clean_body"].split("\n")
        for r in csv.DictReader(open(plan_csv, encoding="utf-8-sig", newline="")) if r["source_id"] in ids}


def contig(ch, n):
    c = set(ch); starts = [s for s in ch if all(k in c for k in range(s, s + n))]
    return list(range(s, s + n)) if starts and (s := rng.choice(starts)) is not None else None


def apart(ch, n):
    for _ in range(2000):
        p = sorted(rng.sample(ch, n))
        if all(b - a >= 2 for a, b in zip(p, p[1:])):
            return p
    return None


aug, skipped, kinds = [], 0, Counter()
for r in full:
    o, g = orig[r["source_id"]], r["text"].split("\n")
    if len(o) != len(g) or min(difflib.SequenceMatcher(None, a, b).ratio() for a, b in zip(o, g)) < MIN_SIM:
        skipped += 1; continue
    L, ch = len(o), [k for k in range(len(o)) if o[k] != g[k]]
    seen = set()
    for kind in KINDS[:AUG_PER_ARTICLE]:
        if kind == "revert":
            n = rng.randint(1, 4)
            if len(ch) < n + 2:
                continue
            human = set(rng.sample(ch, n)); ai = set(range(L)) - human
        else:
            n = rng.randint(1, 6)
            pos = (contig if kind == "splice_contig" else apart)(ch, n) if len(ch) >= n else None
            if pos is None:
                continue
            ai = set(pos)
        key = frozenset(ai)
        if key in seen:
            continue
        seen.add(key)
        row = dict(r)
        row.update(variant_type=f"aug_{kind}{n}", text="\n".join(g[k] if k in ai else o[k] for k in range(L)),
                   line_labels=json.dumps([int(k in ai) for k in range(L)]), ai_line_count=len(ai),
                   unchanged_ai_line_indices=json.dumps(sorted(k for k in ai if o[k] == g[k])),
                   mask_start_sentence_idx="", mask_end_sentence_idx_exclusive="")
        aug.append(row); kinds[f"aug_{kind}"] += 1

d2 = train + aug
path = os.path.join(out_dir, "plcm_v8_train_D2.csv")
w = csv.DictWriter(open(path, "w", encoding="utf-8-sig", newline=""), fieldnames=list(train[0])); w.writeheader(); w.writerows(d2)
lab = [l for x in d2 for l in json.loads(x["line_labels"])]
rep = {"original_articles": len(train), "eligible_full_articles": len(full) - skipped, "skipped_full_articles": skipped,
       "augmented_articles": len(aug), "total_articles": len(d2), "augmented_share": round(len(aug) / len(d2), 3),
       "ai_line_ratio": round(sum(lab) / len(lab), 4), "augmented_kinds": dict(sorted(kinds.items())),
       "settings": {"seed": SEED, "min_aligned_similarity": MIN_SIM, "aug_per_article": AUG_PER_ARTICLE}}
json.dump(rep, open(os.path.join(out_dir, "d2_build_report.json"), "w"), indent=1)
print(json.dumps(rep, indent=1))
