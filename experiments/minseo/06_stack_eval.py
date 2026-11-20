"""Evaluate every single model, the three combinations and the context tests; write one results table.

Fitting rule (same for all feature-based models):
  - models are fitted on VALIDATION lines (ELECTRA saw the train lines, so its train scores are too good
    to fit on; using validation for every model keeps the comparison fair)
  - 5-fold cross-fitting over validation ARTICLES gives out-of-fold scores, and the threshold is the one
    with the best out-of-fold AI-line F1 (same 197-quantile search as experiments/jaemin)
  - the model is then refitted on all validation lines and applied to test once
  - classifier: standardize features + logistic regression
ELECTRA alone needs no extra model: its validation scores give the threshold directly.

Context tests: the "shuffled" rows keep the model fitted on normal validation inputs and only shuffle
the test articles' line order, so they measure how much a trained model relies on the real line order.

Missing inputs (a step not run yet) are skipped and listed at the end of the table.
Outputs: results/all_results.md, results/all_results.json
Usage: python 06_stack_eval.py
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common

common.download()
df = {s: common.line_table(common.load_articles(s)) for s in ("validation", "test")}


# ---------------------------------------------------------------- load feature groups
def read_csv(*parts):
    p = os.path.join(common.OUT_DIR, *parts)
    return pd.read_csv(p) if os.path.exists(p) else None


def electra(run, split_file):
    p = os.path.join(common.OUT_DIR, run, split_file)
    if not os.path.exists(p):
        return None
    s = np.clip(np.load(p).astype(float), 1e-6, 1 - 1e-6)
    return pd.DataFrame({"electra_logit": np.log(s / (1 - s))})


def gpt2(split, variant, rename_to=None):
    f = read_csv("gpt2", f"features_{split}.csv")
    if f is None:
        return None
    f = f[[c for c in f.columns if c.startswith(f"gpt2_{variant}_")]].copy()
    if rename_to:
        f.columns = [c.replace(f"gpt2_{variant}_", f"gpt2_{rename_to}_") for c in f.columns]
    f["doc"] = df[split]["doc"].to_numpy()
    return common.add_article_diff(f, [c for c in f.columns if c != "doc"]).drop(columns="doc")


def group(name, split):
    if name == "E":
        return electra("electra_ctx1", "val_scores.npy" if split == "validation" else "test_scores.npy")
    if name == "E_shuf":
        return electra("electra_ctx1", "test_shuffled_scores.npy")
    if name == "E0":
        return electra("electra_ctx0", "val_scores.npy" if split == "validation" else "test_scores.npy")
    if name in ("G_line", "G_ctx"):
        return gpt2(split, name[2:])
    if name == "G_shuf":
        return gpt2(split, "shuf", rename_to="ctx")  # same column names as G_ctx, so a G_ctx model applies
    files = {"N": ("ngram",), "S": ("style",), "A_data": ("adjadv", "adj_data"), "A_gpt": ("adjadv", "adj_gpt")}
    f = read_csv(files[name][0], f"features_{split}.csv")
    if f is not None and name.startswith("A_"):
        f = f[[c for c in f.columns if c.startswith(files[name][1] + "_")]]
        if f.shape[1] == 0 or f.to_numpy().std() == 0:
            return None  # e.g. GPT word list not filled in yet
    return f


def features(names, split):
    parts = [group(n, split) for n in names]
    if any(p is None for p in parts):
        return None
    return pd.concat(parts, axis=1)


# ---------------------------------------------------------------- one experiment
def run(val_groups, test_groups):
    Xv, Xt = features(val_groups, "validation"), features(test_groups, "test")
    if Xv is None or Xt is None:
        return None
    yv, groups = df["validation"]["y"].to_numpy(), df["validation"]["doc"].to_numpy()
    if list(Xv.columns) == ["electra_logit"]:  # ELECTRA alone: threshold straight from its scores
        sv, st = Xv.iloc[:, 0].to_numpy(), Xt.iloc[:, 0].to_numpy()
    else:
        make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
        sv = np.zeros(len(yv))
        for tr, te in GroupKFold(n_splits=5).split(Xv, yv, groups):
            sv[te] = make().fit(Xv.iloc[tr], yv[tr]).predict_proba(Xv.iloc[te])[:, 1]
        st = make().fit(Xv, yv).predict_proba(Xt[Xv.columns])[:, 1]
    th = common.pick_threshold(yv, sv)
    return dict(validation=common.metrics(df["validation"], sv, th)["overall"],
                test=common.metrics(df["test"], st, th), n_features=Xv.shape[1])


EXPERIMENTS = [
    ("단독", "ELECTRA (문맥 있음)", ["E"], ["E"]),
    ("단독", "GPT-2 (조건부 PPL)", ["G_ctx"], ["G_ctx"]),
    ("단독", "n-gram LM", ["N"], ["N"]),
    ("단독", "문체 피처", ["S"], ["S"]),
    ("단독", "형용사·부사 (데이터 χ² 목록)", ["A_data"], ["A_data"]),
    ("단독", "형용사·부사 (GPT 자기 보고 목록)", ["A_gpt"], ["A_gpt"]),
    ("조합", "1. n-gram LM + ELECTRA", ["E", "N"], ["E", "N"]),
    ("조합", "2. 문체 피처 + GPT-2", ["S", "G_ctx"], ["S", "G_ctx"]),
    ("조합", "3. ELECTRA + GPT-2", ["E", "G_ctx"], ["E", "G_ctx"]),
    ("문맥", "ELECTRA 문맥 없음", ["E0"], ["E0"]),
    ("문맥", "ELECTRA 줄 섞기 (test)", ["E"], ["E_shuf"]),
    ("문맥", "GPT-2 줄 PPL (문맥 없음)", ["G_line"], ["G_line"]),
    ("문맥", "GPT-2 줄 섞기 (test)", ["G_ctx"], ["G_shuf"]),
    ("문맥", "3. ELECTRA + GPT-2 줄 섞기 (test)", ["E", "G_ctx"], ["E_shuf", "G_shuf"]),
]
# Jaemin's KLUE-RoBERTa without post-processing (experiments/jaemin/klue_roberta_analysis.md, same test split)
REFERENCE = dict(f1=0.792, precision=0.760, recall=0.828, auroc=0.929, human_fp=0.111,
                 kinds=dict(front=0.715, middle=0.654, end=0.665, full=0.924))

results, skipped = {}, []
for section, name, vg, tg in EXPERIMENTS:
    r = run(vg, tg)
    if r is None:
        skipped.append(name)
    else:
        results[name] = dict(section=section, **r)
        print(f"{name}: test F1 {r['test']['overall']['f1']}", flush=True)

# ---------------------------------------------------------------- write table
fmt = lambda v: "" if v is None else f"{v:.3f}"
kinds = ["front", "middle", "end", "full"]
head = ["구분", "모델", "피처 수", "val F1", "test F1", "정밀도", "재현율", "AUROC", "human 오탐률"] + [f"F1 {k}" for k in kinds]
lines = ["# 민서 실험 전체 결과 (test, 줄 단위)", "",
         "기준값은 validation으로 정하고 test는 한 번만 평가. 피처 모델과 조합은 validation 기사 5-fold로 기준값을 고른 뒤 "
         "validation 전체로 다시 학습해 test에 적용. 줄 섞기 행은 test 기사만 줄 순서를 섞음.", "",
         "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
for name, r in results.items():
    t = r["test"]; o = t["overall"]
    row = [r["section"], name, str(r["n_features"]), fmt(r["validation"]["f1"]), fmt(o["f1"]), fmt(o["precision"]),
           fmt(o["recall"]), fmt(o["auroc"]), fmt(t["human_fp_rate"])] + [fmt(t["by_kind"].get(k, {}).get("f1")) for k in kinds]
    lines.append("| " + " | ".join(row) + " |")
ref = REFERENCE
lines.append("| 참고 | 재민 KLUE-RoBERTa (후처리 없음) | | | " + " | ".join(
    fmt(v) for v in (ref["f1"], ref["precision"], ref["recall"], ref["auroc"], ref["human_fp"])) + " | "
    + " | ".join(fmt(ref["kinds"][k]) for k in kinds) + " |")
if skipped:
    lines += ["", "아직 입력이 없어 건너뛴 실험: " + ", ".join(skipped)]
os.makedirs(common.RESULTS_DIR, exist_ok=True)
with open(os.path.join(common.RESULTS_DIR, "all_results.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(common.RESULTS_DIR, "all_results.json"), "w", encoding="utf-8") as f:
    json.dump(dict(results=results, skipped=skipped), f, indent=1, ensure_ascii=False)
print("\n".join(lines))
