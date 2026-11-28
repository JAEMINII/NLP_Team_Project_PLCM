"""Contiguity test (Colab GPU, inference only, no training).

Do the trained models rely on "AI lines come in runs"? Test articles are built from the TEST full rewrites, whose
lines are aligned 1:1 with the original article. In each article three changed interior lines are made AI and the
rest are the original human lines, in two paired layouts:
  contig3   three consecutive AI lines (like front/middle/end)
  scatter3  three isolated AI lines with at least two human lines between any two of them
Same articles, same generator lines, only the layout differs. A model that uses a contiguity prior should lose much
more on scatter3. Thresholds and HMM settings are the ones chosen on validation (report.json / postprocess.json);
nothing is tuned on these articles.

Inputs: --csv plcm_v8_scatter_test.csv (built locally, contains article text, not in Git),
        --runs the Drive PLCM_runs folder with the trained models.
Output: <runs>/scatter_test/summary.json (+ scores per model).
Usage:  !python scatter_eval.py --csv plcm_v8_scatter_test.csv --runs /content/drive/MyDrive/PLCM_runs
"""
import argparse, csv, json, os, subprocess
import numpy as np, torch
from torch import nn
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--runs", required=True)
ap.add_argument("--models", default="klue_line_ctx0,klue_line_ctx1,klue_line_ctx2,klue_article")
ap.add_argument("--check_test", type=int, default=1, help="also score the real test set to confirm report.json is reproduced")
args = ap.parse_args()
OUT = os.path.join(args.runs, "scatter_test"); os.makedirs(OUT, exist_ok=True)
csv.field_size_limit(10**9)
dev = "cuda"


def load(path):
    arts = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig", newline="")):
        arts.append(dict(lines=r["text"].split("\n"), y=np.array(json.loads(r["line_labels"]), float), kind=r["variant_type"]))
    return arts


# ---------------------------------------------------------------- line classifiers (klue_roberta_line_v2.py)
@torch.no_grad()
def line_scores(run_dir, arts):
    a = json.load(open(os.path.join(run_dir, "report.json")))["args"]
    mdir = os.path.join(run_dir, "model")
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForSequenceClassification.from_pretrained(mdir).to(dev).eval()
    c = a["context"]; first, ctx = [], []
    for art in arts:
        L = art["lines"]
        for k in range(len(L)):
            first.append(L[k])
            ctx.append(" ".join(L[max(0, k - c):k]) + " [SEP] " + " ".join(L[k + 1:k + 1 + c]) if c else "")
    out = []
    for i in range(0, len(first), 128):
        if c:
            enc = tok(first[i:i + 128], ctx[i:i + 128], truncation="longest_first", max_length=a["maxlen"], padding=True,
                      return_tensors="pt", return_token_type_ids=False)
        else:
            enc = tok(first[i:i + 128], truncation=True, max_length=a["maxlen"], padding=True, return_tensors="pt",
                      return_token_type_ids=False)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.softmax(model(**enc.to(dev)).logits.float(), -1)[:, 1].cpu().numpy())
    del model; torch.cuda.empty_cache()
    return np.concatenate(out)


# ---------------------------------------------------------------- whole-article tagger (klue_roberta_article.py)
class Tagger(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name); self.head = nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, ids, mask, tl, nlines):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        B, T, H = h.shape; maxl = int(nlines.max())
        seg = torch.where(tl >= 0, tl + torch.arange(B, device=ids.device)[:, None] * maxl, B * maxl)
        sums = torch.zeros(B * maxl + 1, H, device=ids.device).index_add_(0, seg.view(-1), h.view(-1, H))
        cnt = torch.zeros(B * maxl + 1, device=ids.device).index_add_(0, seg.view(-1), torch.ones(B * T, device=ids.device))
        rep = (sums[:-1] / cnt[:-1].clamp(min=1)[:, None]).view(B, maxl, H)
        return self.head(rep).squeeze(-1)


@torch.no_grad()
def article_scores(run_dir, arts):
    a = json.load(open(os.path.join(run_dir, "report.json")))["args"]
    tok = AutoTokenizer.from_pretrained(a["model"]); CLS, SEP, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    model = Tagger(a["model"]).to(dev)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model_state.pt"), map_location=dev)); model.eval()
    ws = []
    for ai, art in enumerate(arts):
        ids = [t[:a["line_max"]] for t in tok(art["lines"], add_special_tokens=False)["input_ids"]]
        n, start = len(ids), 0
        while True:
            toks, tl, lines, k = [CLS], [-1], [], start
            while k < n and len(toks) + len(ids[k]) + 1 <= a["maxlen"]:
                toks += ids[k] + [SEP]; tl += [len(lines)] * len(ids[k]) + [-1]; lines.append(k); k += 1
            ws.append((toks, tl, lines, ai))
            if k >= n:
                break
            start = max(start + 1, start + len(lines) // 2)
    acc = [np.zeros(len(art["lines"])) for art in arts]; cnt = [np.zeros(len(art["lines"])) for art in arts]
    for i in range(0, len(ws), 32):
        chunk = ws[i:i + 32]; T = max(len(w[0]) for w in chunk); B = len(chunk)
        ids_t = torch.full((B, T), PAD); mask = torch.zeros(B, T, dtype=torch.long); tl_t = torch.full((B, T), -1)
        for b, (t, l, _, _) in enumerate(chunk):
            ids_t[b, :len(t)] = torch.tensor(t); mask[b, :len(t)] = 1; tl_t[b, :len(l)] = torch.tensor(l)
        nl = torch.tensor([len(w[2]) for w in chunk])
        with torch.autocast("cuda", dtype=torch.float16):
            p = torch.sigmoid(model(ids_t.to(dev), mask.to(dev), tl_t.to(dev), nl.to(dev)).float()).cpu().numpy()
        for b, (_, _, lines, ai) in enumerate(chunk):
            for j, k in enumerate(lines):
                acc[ai][k] += p[b, j]; cnt[ai][k] += 1
    del model; torch.cuda.empty_cache()
    return np.concatenate([x / c for x, c in zip(acc, cnt)])


# ---------------------------------------------------------------- HMM post-processing (postprocess_line_scores.py)
def hmm(arts, s, pp):
    hp, ch = pp["hmm_parameters_from_train"], pp["chosen_on_validation"]
    A, pi1, prior, T = np.array(hp["transition"]), hp["start_ai"], hp["ai_prior"], ch["param"]
    logit = lambda p: np.log(p / (1 - p))
    out, k = [], 0
    for art in arts:
        x = np.clip(s[k:k + len(art["lines"])], 1e-6, 1 - 1e-6); k += len(x)
        e = np.stack([np.ones_like(x), np.exp(T * logit(x) - logit(prior))], 1); e /= e.sum(1, keepdims=True)
        n = len(x); f = np.zeros((n, 2)); b = np.ones((n, 2))
        f[0] = np.array([1 - pi1, pi1]) * e[0]; f[0] /= f[0].sum()
        for i in range(1, n):
            f[i] = (f[i - 1] @ A) * e[i]; f[i] /= f[i].sum()
        for i in range(n - 2, -1, -1):
            b[i] = A @ (e[i + 1] * b[i + 1]); b[i] /= b[i].sum()
        post = f * b; out.append(post[:, 1] / post.sum(1))
    return np.concatenate(out), ch["threshold"]


# ---------------------------------------------------------------- metrics
def f1_auc(y, s, th):
    p = s >= th; tp = (y * p).sum(); f1 = 2 * tp / (y.sum() + p.sum()) if y.sum() + p.sum() else 0.0
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = y.sum()
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    return float(f1), float(auc)


def report(arts, s, th):
    res = {}
    for kind in ("contig3", "scatter3"):
        y, sc, adj, edge = [], [], [], []
        k = 0
        for art in arts:
            n = len(art["lines"]); seg = s[k:k + n]; k += n
            if art["kind"] != kind:
                continue
            lab = art["y"]; y.append(lab); sc.append(seg)
            nb = [[lab[j] for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)]
            adj.append([lab[i] == 0 and 1 in nb[i] for i in range(n)])
            edge.append([lab[i] == 1 and 0 in nb[i] for i in range(n)])
        y, sc, adj, edge = map(np.concatenate, (y, sc, adj, edge))
        p = sc >= th; f1, auc = f1_auc(y, sc, th); tp = (y * p).sum()
        hum = y == 0
        res[kind] = dict(f1=round(f1, 4), auroc=round(auc, 4), precision=round(float(tp / max(p.sum(), 1)), 4),
                         recall=round(float(tp / y.sum()), 4),
                         adj_human_fp=round(float(p[hum & adj].mean()), 4), far_human_fp=round(float(p[hum & ~adj].mean()), 4),
                         ai_mean_score=round(float(sc[y == 1].mean()), 4), adj_human_mean_score=round(float(sc[hum & adj].mean()), 4))
    res["f1_drop_scatter_vs_contig"] = round(res["contig3"]["f1"] - res["scatter3"]["f1"], 4)
    return res


arts = load(args.csv)
print({k: sum(a["kind"] == k for a in arts) for k in ("contig3", "scatter3")}, "lines", sum(len(a["lines"]) for a in arts), flush=True)
test = None
if args.check_test:
    os.makedirs("data", exist_ok=True); p = "data/plcm_v8_test.csv"
    if not os.path.exists(p):
        subprocess.run(["curl", "-sL", "https://drive.usercontent.google.com/download?id=1wmnC8NCQ30Zl_RzawHql6dOVlXnW8k-3&export=download&confirm=t", "-o", p], check=True)
    test = load(p)
summary = {}
for name in args.models.split(","):
    d = os.path.join(args.runs, name)
    rep = json.load(open(os.path.join(d, "report.json"))); th = rep["threshold_from_validation"]
    fn = article_scores if os.path.exists(os.path.join(d, "model_state.pt")) else line_scores
    print("===", name, fn.__name__, "threshold", round(th, 4), flush=True)
    s = fn(d, arts); np.save(os.path.join(OUT, f"{name}_scores.npy"), s)
    summary[name] = {"raw": report(arts, s, th)}
    if test is not None:
        st = fn(d, test); yt = np.concatenate([a["y"] for a in test])
        summary[name]["test_check"] = {"reproduced_f1_auc": [round(v, 4) for v in f1_auc(yt, st, th)], "report_json": rep["test_f1_auc"]}
    ppath = os.path.join(d, "postprocess.json")
    if os.path.exists(ppath):
        pp = json.load(open(ppath))
        if pp["chosen_on_validation"]["method"] == "hmm":
            sh, thh = hmm(arts, s, pp); summary[name]["hmm"] = report(arts, sh, thh)
    print(json.dumps(summary[name], ensure_ascii=False), flush=True)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, ensure_ascii=False)

print("\n| model | contig3 F1 | scatter3 F1 | drop | scatter3 adj-human FP | contig3 adj-human FP |")
for name, r in summary.items():
    for tag in ("raw", "hmm"):
        if tag in r:
            x = r[tag]
            print(f"| {name} {tag} | {x['contig3']['f1']} | {x['scatter3']['f1']} | {x['f1_drop_scatter_vs_contig']} | "
                  f"{x['scatter3']['adj_human_fp']} | {x['contig3']['adj_human_fp']} |")
