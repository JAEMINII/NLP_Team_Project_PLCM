"""Evaluate every single model, the combinations, the context tests and the 2nd-round runs; write one report.

Fitting rule (same for all feature-based models):
  - models are fitted on VALIDATION lines (ELECTRA saw the train lines, so its train scores are too good
    to fit on; using validation for every model keeps the comparison fair)
  - 5-fold cross-fitting over validation ARTICLES gives out-of-fold scores, and the threshold is the one
    with the best out-of-fold AI-line F1 (same 197-quantile search as experiments/jaemin)
  - the model is then refitted on all validation lines and applied to test once
  - classifier: standardize features + logistic regression
ELECTRA alone needs no extra model: its validation scores give the threshold directly.

Which ELECTRA run is used: for each context setting, the run with the best VALIDATION F1 over all learning
rates (common.best_electra_run). Every run is still listed in the learning-rate table.
Context tests: the "shuffled" rows keep the model fitted on normal validation inputs and only shuffle the
test articles' line order, so they measure how much a trained model relies on the real line order.

Missing inputs (a step not run yet) are skipped and listed at the end of the report.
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
RUNS = {"E": common.best_electra_run(1), "E0": common.best_electra_run(0)}
for key, drop, adj in (("E_drop", 0.5, 1.0), ("E_adj", 0.0, 2.0)):
    cands = [r for r in common.electra_runs() if r["context"] == 1 and r["ctx_dropout"] == drop
             and r["adj_weight"] == adj and r["shuffle_ctx"] == 0]
    RUNS[key] = max(cands, key=lambda r: r["val_f1"]) if cands else None
RUNS["E_sc"] = common.best_electra_run(1, shuffle_ctx=1)  # trained and evaluated with within-article shuffled context


# ---------------------------------------------------------------- load feature groups
def read_csv(*parts):
    p = os.path.join(common.OUT_DIR, *parts)
    return pd.read_csv(p) if os.path.exists(p) else None


def electra(run, split, shuffled=False, original=False):
    if run is None:
        return None
    fname = "test_shuffled_scores.npy" if shuffled else ("val_scores.npy" if split == "validation" else "test_scores.npy")
    fname = "test_original_scores.npy" if original else fname
    p = os.path.join(run["dir"], fname)
    if not os.path.exists(p):
        return None
    s = np.clip(np.load(p).astype(float), 1e-6, 1 - 1e-6)
    return pd.DataFrame({"electra_logit": np.log(s / (1 - s))})


def with_diff(f, split):
    f = f.copy(); f["doc"] = df[split]["doc"].to_numpy()
    return common.add_article_diff(f, [c for c in f.columns if c != "doc"]).drop(columns="doc")


def gpt2(split, variant, rename_to=None):
    f = read_csv("gpt2", f"features_{split}.csv")
    if f is None:
        return None
    f = f[[c for c in f.columns if c.startswith(f"gpt2_{variant}_")]].copy()
    if rename_to:
        f.columns = [c.replace(f"gpt2_{variant}_", f"gpt2_{rename_to}_") for c in f.columns]
    return with_diff(f, split)


def group(name, split):
    if name in RUNS:
        return electra(RUNS[name], split)
    if name == "E_sc_orig":
        return electra(RUNS["E_sc"], split, original=True)
    if name.endswith("_shuf") and name[:-5] in RUNS:
        return electra(RUNS[name[:-5]], split, shuffled=True)
    if name in ("G_line", "G_ctx"):
        return gpt2(split, name[2:])
    if name == "G_shuf":
        return gpt2(split, "shuf", rename_to="ctx")  # same column names as G_ctx, so a G_ctx model applies
    if name == "L":
        f = read_csv("gpt2_llr", f"features_{split}.csv")
        return None if f is None else with_diff(f, split)
    files = {"N": ("ngram",), "S": ("style",), "A_data": ("adjadv", "adj_data"), "A_gpt": ("adjadv", "adj_gpt")}
    f = read_csv(files[name][0], f"features_{split}.csv")
    if f is not None and name.startswith("A_"):
        f = f[[c for c in f.columns if c.startswith(files[name][1] + "_")]]
        if f.shape[1] == 0 or f.to_numpy().std() == 0:
            return None  # e.g. GPT word list not filled in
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


lr_note = lambda key: f" (lr {RUNS[key]['lr']:.0e})" if RUNS.get(key) else ""
EXPERIMENTS = [
    ("단독", f"ELECTRA 문맥 있음{lr_note('E')}", ["E"], ["E"]),
    ("단독", "GPT-2 (조건부 PPL)", ["G_ctx"], ["G_ctx"]),
    ("단독", "GPT-2 로그비 (사람/AI 파인튜닝)", ["L"], ["L"]),
    ("단독", "n-gram LM", ["N"], ["N"]),
    ("단독", "문체 피처", ["S"], ["S"]),
    ("단독", "형용사·부사 (데이터 χ² 목록)", ["A_data"], ["A_data"]),
    ("단독", "형용사·부사 (GPT 자기 보고 목록)", ["A_gpt"], ["A_gpt"]),
    ("조합", "1. n-gram LM + ELECTRA", ["E", "N"], ["E", "N"]),
    ("조합", "2. 문체 피처 + GPT-2", ["S", "G_ctx"], ["S", "G_ctx"]),
    ("조합", "3. ELECTRA + GPT-2", ["E", "G_ctx"], ["E", "G_ctx"]),
    ("조합", "4. ELECTRA 문맥 없음 + GPT-2 로그비", ["E0", "L"], ["E0", "L"]),
    ("조합", "5. ELECTRA 문맥 있음 + GPT-2 로그비", ["E", "L"], ["E", "L"]),
    ("조합", "6. ELECTRA 기사 안 줄 섞기 + GPT-2 로그비", ["E_sc", "L"], ["E_sc", "L"]),
    ("문맥", f"ELECTRA 문맥 없음{lr_note('E0')}", ["E0"], ["E0"]),
    ("문맥", "ELECTRA 줄 섞기 (test)", ["E"], ["E_shuf"]),
    ("문맥", "GPT-2 줄 PPL (문맥 없음)", ["G_line"], ["G_line"]),
    ("문맥", "GPT-2 줄 섞기 (test)", ["G_ctx"], ["G_shuf"]),
    ("문맥", "3. ELECTRA + GPT-2 줄 섞기 (test)", ["E", "G_ctx"], ["E_shuf", "G_shuf"]),
    ("문맥", f"ELECTRA 기사 안 줄 섞기 (학습·평가 모두){lr_note('E_sc')}", ["E_sc"], ["E_sc"]),
    ("문맥", "ELECTRA 기사 안 줄 섞기 학습, 원래 순서 test", ["E_sc"], ["E_sc_orig"]),
    ("보정", f"문맥 드롭아웃 0.5{lr_note('E_drop')}", ["E_drop"], ["E_drop"]),
    ("보정", "문맥 드롭아웃 0.5 줄 섞기 (test)", ["E_drop"], ["E_drop_shuf"]),
    ("보정", f"옆 줄 loss 가중치 2{lr_note('E_adj')}", ["E_adj"], ["E_adj"]),
    ("보정", "옆 줄 loss 가중치 2 줄 섞기 (test)", ["E_adj"], ["E_adj_shuf"]),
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

# ---------------------------------------------------------------- write report
fmt = lambda v: "" if v is None else f"{v:.3f}"
pct = lambda v: "" if v is None else f"{100 * v:.1f}%"
kinds = ["front", "middle", "end", "full"]
lines = ["# 민서 실험 전체 결과 (test, 줄 단위)", "",
         "기준값은 validation으로 정하고 test는 한 번만 평가. 피처 모델과 조합은 validation 기사 5-fold로 기준값을 고른 뒤 "
         "validation 전체로 다시 학습해 test에 적용. 줄 섞기 행은 test 기사만 줄 순서를 섞음. "
         "ELECTRA는 설정마다 validation F1이 가장 좋은 학습률의 실행을 씀.", "",
         "옆 줄 오탐률 = 부분 재작성 기사(front/middle/end)에서 AI 구간 바로 옆 사람 줄을 AI로 판정한 비율. "
         "가장자리 재현율 = 같은 기사에서 사람 줄과 맞닿은 AI 줄을 찾은 비율(안쪽 재현율은 양옆이 모두 AI인 줄).", "",
         "## 전체 결과", ""]
head = ["구분", "모델", "피처 수", "val F1", "test F1", "정밀도", "재현율", "AUROC", "human 오탐률",
        "옆 줄 오탐률", "가장자리 재현율"] + [f"F1 {k}" for k in kinds]
lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
for name, r in results.items():
    t = r["test"]; o = t["overall"]; dg = t["diagnostics"]
    row = [r["section"], name, str(r["n_features"]), fmt(r["validation"]["f1"]), fmt(o["f1"]), fmt(o["precision"]),
           fmt(o["recall"]), fmt(o["auroc"]), pct(t["human_fp_rate"]), pct(dg["adj_human_fp_rate"]),
           pct(dg["ai_edge_recall"])] + [fmt(t["by_kind"].get(k, {}).get("f1")) for k in kinds]
    lines.append("| " + " | ".join(row) + " |")
ref = REFERENCE
lines.append("| 참고 | 재민 KLUE-RoBERTa (후처리 없음) | | | " + " | ".join(
    fmt(v) for v in (ref["f1"], ref["precision"], ref["recall"], ref["auroc"])) + f" | {pct(ref['human_fp'])} | | | "
    + " | ".join(fmt(ref["kinds"][k]) for k in kinds) + " |")

# learning-rate table: every plain ELECTRA run (no correction option)
lines += ["", "## ELECTRA 학습률별 성능", "",
          "선택 기준은 validation F1. test 값은 참고용이다. ✓ = 위 표에 쓰인 실행.", "",
          "| 문맥 | 학습률 | val F1 | val AUROC | test F1 | test AUROC | 학습(분) | 폴더 |", "|---|---|---|---|---|---|---|---|"]
plain = sorted([r for r in common.electra_runs() if r["ctx_dropout"] == 0 and r["adj_weight"] == 1
                and r["shuffle_ctx"] == 0],
               key=lambda r: (-r["context"], r["lr"]))
for r in plain:
    v, t = r["report"]["validation"], r["report"]["test"]["overall"]
    chosen = " ✓" if RUNS["E" if r["context"] else "E0"] and RUNS["E" if r["context"] else "E0"]["name"] == r["name"] else ""
    lines.append(f"| {'있음' if r['context'] else '없음'} | {r['lr']:.0e}{chosen} | {fmt(v['f1'])} | {fmt(v['auroc'])} | "
                 f"{fmt(t['f1'])} | {fmt(t['auroc'])} | {r['report'].get('train_minutes', '')} | {r['name']} |")

# correction table: base vs context dropout vs neighbour loss weight, with the shuffle drop
lines += ["", "## ELECTRA 보정 비교 (문맥 있음)", "",
          "| 모델 | test F1 | AUROC | 옆 줄 오탐률 | 먼 사람 줄 오탐률 | 가장자리 재현율 | 안쪽 재현율 | 줄 섞기 F1 | 섞기 하락폭 |",
          "|---|---|---|---|---|---|---|---|---|"]
for key, label in (("E", "보정 없음"), ("E_drop", "문맥 드롭아웃 0.5"), ("E_adj", "옆 줄 loss 가중치 2")):
    rr = RUNS.get(key)
    if rr is None or "test_shuffled" not in rr["report"]:
        continue
    t, sh = rr["report"]["test"], rr["report"]["test_shuffled"]
    dg = t.get("diagnostics") or common.metrics(df["test"], np.load(os.path.join(rr["dir"], "test_scores.npy")),
                                                t["threshold"])["diagnostics"]
    drop = t["overall"]["f1"] - sh["overall"]["f1"]
    lines.append(f"| {label} (lr {rr['lr']:.0e}) | {fmt(t['overall']['f1'])} | {fmt(t['overall']['auroc'])} | "
                 f"{pct(dg['adj_human_fp_rate'])} | {pct(dg['far_human_fp_rate'])} | {pct(dg['ai_edge_recall'])} | "
                 f"{pct(dg['ai_inner_recall'])} | {fmt(sh['overall']['f1'])} | {fmt(drop)} |")

if skipped:
    lines += ["", "아직 입력이 없어 건너뛴 실험: " + ", ".join(skipped)]
os.makedirs(common.RESULTS_DIR, exist_ok=True)
with open(os.path.join(common.RESULTS_DIR, "all_results.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(common.RESULTS_DIR, "all_results.json"), "w", encoding="utf-8") as f:
    json.dump(dict(results=results, skipped=skipped,
                   electra_runs=[{k: v for k, v in r.items() if k not in ("report", "dir", "mtime")} for r in plain],
                   electra_used={k: (v["name"] if v else None) for k, v in RUNS.items()}),
              f, indent=1, ensure_ascii=False)
print("\n".join(lines))
