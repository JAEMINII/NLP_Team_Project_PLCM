"""Adjective / adverb features: data-selected words vs words GPT says it uses often (CPU).

Word extraction (Kiwi morphemes; Kiwi splits many adjectives and adverbs, so a few patterns are joined):
  ADJ  VA                                     명확하, 충분하
       noun or root + XSA                     중요+하 -> 중요하, 자연+스럽 -> 자연스럽
       noun + 적/XSN + 이/VCP + ETM           구체+적+이+ㄴ -> 구체적이  ("-적인")
       noun + 되/XSV + ETM                    일관+되+ㄴ -> 일관되      (verb form used as a modifier)
  ADV  MAG, MAJ                               특히, 또한, 충분히
       noun + 적/XSN + 으로/JKB               효과+적+으로 -> 효과적으로  ("-적으로")

1. Count, on TRAIN lines (identical-to-original AI lines left out), in how many AI lines and human lines
   each word appears. Words seen in fewer than --min_count lines are skipped.
2. Score every word with chi-square (2x2 table: word present / absent x AI / human) and with smoothed
   log-odds (AI vs human). The data list = for each of ADJ and ADV, the --top words with the highest
   chi-square among words whose log-odds is positive (more common in AI lines).
3. The GPT list = words in gpt_selfreport_words.txt under the [형용사] and [부사] headers (what GPT answered
   to "give me 10 adjectives and 10 adverbs you often use"), reduced to lemmas with the same rules.
4. Features for validation and test lines: presence (0/1) of each listed word, and the number of listed
   ADJ and ADV words in the line, for each list separately.
Outputs in $PLCM_OUT/adjadv/: word_scores.csv (all words), features_{validation,test}.csv,
and results/adj_adv_lists.md comparing the two lists (overlap, rank of each GPT word in the data ranking).
Usage: python 04_adj_adv.py
"""
import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd
from kiwipiepy import Kiwi

import common

ap = argparse.ArgumentParser()
ap.add_argument("--top", type=int, default=10, help="words per category (ADJ, ADV) in the data list")
ap.add_argument("--min_count", type=int, default=20)
ap.add_argument("--alpha", type=float, default=0.5, help="smoothing for log-odds")
ap.add_argument("--gpt_words", default=os.path.join(common.HERE, "gpt_selfreport_words.txt"))
args = ap.parse_args()
CATS = {"ADJ": "형용사", "ADV": "부사"}


def word_list(t):
    """[(lemma, category), ...] in line order for a list of (form, tag) morphemes."""
    out, n = [], len(t)
    tag = lambda i: t[i][1] if 0 <= i < n else None
    for i, (w, g) in enumerate(t):
        if g == "VA":
            out.append((w, "ADJ"))
        elif g == "XSA" and tag(i - 1) in ("NNG", "XR"):
            out.append((t[i - 1][0] + w, "ADJ"))
        elif g == "VCP" and t[i - 1:i] == [("적", "XSN")] and tag(i - 2) == "NNG" and tag(i + 1) == "ETM":
            out.append((t[i - 2][0] + "적이", "ADJ"))
        elif g == "XSV" and w == "되" and tag(i - 1) == "NNG" and tag(i + 1) == "ETM":
            out.append((t[i - 1][0] + "되", "ADJ"))
        elif g in ("MAG", "MAJ"):
            out.append((w, "ADV"))
        elif g == "JKB" and w in ("으로", "로") and t[i - 1:i] == [("적", "XSN")] and tag(i - 2) == "NNG":
            out.append((t[i - 2][0] + "적으로", "ADV"))
    return [f"{w}/{c}" for w, c in out]


common.download()
arts = {s: common.load_articles(s) for s in common.SPLITS}
toks = {s: common.kiwi_tokens(s, arts[s]) for s in common.SPLITS}

# ---------------------------------------------------------------- 1-2. score words on train
df_tr = common.line_table(arts["train"])
keep = (df_tr["unchanged"] == 0).to_numpy()
y = df_tr["y"].to_numpy()[keep]
sets = [set(word_list(t)) for t, k in zip(toks["train"], keep) if k]
n_ai, n_h = int((y == 1).sum()), int((y == 0).sum())
c_ai, c_h = Counter(), Counter()
for ws, lab in zip(sets, y):
    (c_ai if lab == 1 else c_h).update(ws)

rows = []
for w in set(c_ai) | set(c_h):
    a, h = c_ai[w], c_h[w]
    if a + h < args.min_count:
        continue
    b, d = n_ai - a, n_h - h  # lines without the word
    n = n_ai + n_h
    chi2 = n * (a * d - b * h) ** 2 / ((a + b) * (h + d) * (a + h) * (b + d))
    lo = np.log((a + args.alpha) / (b + args.alpha)) - np.log((h + args.alpha) / (d + args.alpha))
    rows.append((w, w.split("/")[1], a, h, a / n_ai, h / n_h, chi2, lo))
scores = pd.DataFrame(rows, columns=["word", "cat", "ai_lines", "human_lines", "ai_rate", "human_rate",
                                     "chi2", "log_odds"])
scores = scores.sort_values("chi2", ascending=False).reset_index(drop=True)
scores["chi2_rank"] = scores.groupby("cat").cumcount() + 1  # rank within ADJ or ADV
scores.to_csv(common.out_path("adjadv", "word_scores.csv"), index=False)
data_list = {c: scores.loc[(scores["cat"] == c) & (scores["log_odds"] > 0), "word"].head(args.top).tolist()
             for c in CATS}

# ---------------------------------------------------------------- 3. GPT list as lemmas
gpt_raw = {c: [] for c in CATS}  # (answer as written, lemma or None)
gpt_list = {c: [] for c in CATS}
if os.path.exists(args.gpt_words):
    kiwi = Kiwi()
    section = None
    for raw in open(args.gpt_words, encoding="utf-8"):
        raw = raw.strip()
        if raw in ("[형용사]", "[부사]"):
            section = "ADJ" if raw == "[형용사]" else "ADV"
            continue
        if not raw or raw.startswith("#") or section is None:
            continue
        found = word_list([(t.form, t.tag.split("-")[0]) for t in kiwi.tokenize(raw)])
        lem = found[0] if found else None
        gpt_raw[section].append((raw, lem))
        if lem and lem not in gpt_list[section]:
            gpt_list[section].append(lem)
print("data list:", data_list, "\nGPT list:", gpt_list, flush=True)

# ---------------------------------------------------------------- 4. features
for s in ("validation", "test"):
    ws = [set(word_list(t)) for t in toks[s]]
    cols = {}
    for name, lists in (("adj_data", data_list), ("adj_gpt", gpt_list)):
        allw = lists["ADJ"] + lists["ADV"]
        for i, w in enumerate(allw):
            cols[f"{name}_{i}"] = [int(w in x) for x in ws]
        for c in CATS:
            cols[f"{name}_count_{c}"] = [sum(w in x for w in lists[c]) for x in ws]
    pd.DataFrame(cols).to_csv(common.out_path("adjadv", f"features_{s}.csv"), index=False)

# ---------------------------------------------------------------- list comparison report
idx = scores.set_index("word")
n_cat = scores["cat"].value_counts().to_dict()
lines = ["# 형용사·부사 목록 비교: 데이터(χ²) vs GPT 자기 보고", "",
         f"train 줄 기준 (AI {n_ai}줄, 사람 {n_h}줄, 원문과 같은 AI 줄 제외). 등장 {args.min_count}줄 미만 단어는 제외. "
         "χ² 순위는 형용사·부사 각각 안에서의 순위.", ""]
for c, kname in CATS.items():
    lines += [f"## {kname}: 데이터에서 뽑은 목록 (AI 쪽, χ² 상위)", "",
              "| 순위 | 단어 | AI 줄 비율 | 사람 줄 비율 | χ² | log-odds |", "|---:|---|---:|---:|---:|---:|"]
    for w in data_list[c]:
        r = idx.loc[w]
        lines.append(f"| {int(r.chi2_rank)} | {w} | {r.ai_rate:.4f} | {r.human_rate:.4f} | {r.chi2:.1f} | {r.log_odds:.3f} |")
    lines += ["", f"## {kname}: GPT가 말한 목록", "",
              "| GPT 답 | 표제어 | χ² 순위 | AI 줄 비율 | 사람 줄 비율 | log-odds |", "|---|---|---:|---:|---:|---:|"]
    for raw, lem in gpt_raw[c]:
        if lem in idx.index:
            r = idx.loc[lem]
            lines.append(f"| {raw} | {lem} | {int(r.chi2_rank)} / {n_cat.get(r['cat'], 0)} | {r.ai_rate:.4f} | "
                         f"{r.human_rate:.4f} | {r.log_odds:.3f} |")
        else:
            lines.append(f"| {raw} | {lem or '분석 안 됨'} | "
                         f"{'-' if lem is None else f'train 등장 {args.min_count}줄 미만'} | | | |")
    overlap = sorted(set(data_list[c]) & set(gpt_list[c]))
    ai_side = sum(1 for _, l in gpt_raw[c] if l in idx.index and idx.loc[l].log_odds > 0)
    lines += ["", f"겹치는 단어: {len(overlap)}개 {overlap}",
              f"GPT 목록 중 AI 쪽으로 치우친 단어(log-odds > 0): {ai_side} / {len(gpt_raw[c])}", ""]
os.makedirs(common.RESULTS_DIR, exist_ok=True)
with open(os.path.join(common.RESULTS_DIR, "adj_adv_lists.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
