"""KLUE-RoBERTa whole-article line tagger (improvement plan, experiment 3a; Colab GPU).

Each article is fed as consecutive lines separated by the tokenizer's SEP token, packed into windows of at
most 512 tokens (long articles get overlapping windows that move by about half a window). A line's
representation is the mean of its token states; a linear head gives one AI logit per line. Lines covered
by several windows get the mean score. Lines identical to the original (unchanged_ai_line_indices) get zero
loss weight in training. Validation and test scores are saved in CSV line order.
Optional --span_loss L adds L * (expected missed AI lines in the window)^2 / AI lines in window
(penalises missing many lines of one AI span at once; off by default).
Protocol.md round 2 options: --train_csv (train on D1 instead of plcm_v8_train.csv), --layout_dir (also score the
T2 sets -> {val,test}_layout_scores.npy), --eval_only (load <out>/model_state.pt and only write the T2 scores),
--exclude_provider P (drop that provider's AI articles from training only: openai, anthropic or google; human
articles stay; validation and test are scored in full so the held-out provider can be evaluated separately).
--perturb_dir D also scores every D/<name>.csv (perturbed copies of the test set from final_analysis.py
perturb_build) -> perturb_<name>_scores.npy; works with --eval_only on a trained model.
--head ctx replaces the linear head: each line representation is joined with its difference from the window mean
(how the line differs from the rest of the article) and passed through a 1-layer BiLSTM over the window's lines
(line order learned with the encoder instead of the HMM added afterwards); --head_lr sets the head's learning rate.
Usage: !python klue_roberta_article.py --seed 20261120 --out /content/drive/MyDrive/PLCM_runs/klue_article
"""
import argparse, csv, glob, json, os, random, subprocess, time
import numpy as np, torch
from torch import nn
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=20261120)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="klue/roberta-base")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--maxlen", type=int, default=512)
ap.add_argument("--line_max", type=int, default=128)
ap.add_argument("--span_loss", type=float, default=0.0)
ap.add_argument("--train_csv", default=None)
ap.add_argument("--layout_dir", default=None)
ap.add_argument("--eval_only", action="store_true")
ap.add_argument("--exclude_provider", choices=["openai", "anthropic", "google"], default=None)
ap.add_argument("--perturb_dir", default=None)
ap.add_argument("--head", choices=["linear", "ctx"], default="linear")
ap.add_argument("--head_lr", type=float, default=None)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
IDS = {"train": "161S2yEVWt9pDvX6v9fTbLBjhg_lyVXMl", "validation": "1RdhPHjXfBz6Vf9p1ibpWKcIPYLEnOcCa",
       "test": "1wmnC8NCQ30Zl_RzawHql6dOVlXnW8k-3"}
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
csv.field_size_limit(10**9)
os.makedirs("data", exist_ok=True)
for s, i in IDS.items():
    p = f"data/plcm_v8_{s}.csv"
    if not os.path.exists(p):
        subprocess.run(["curl", "-sL", f"https://drive.usercontent.google.com/download?id={i}&export=download&confirm=t", "-o", p], check=True)
tok = AutoTokenizer.from_pretrained(args.model)
CLS, SEP, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id


def load(path, exclude=None):
    arts = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig", newline="")):
        if exclude and r["generator_provider"].lower() == exclude:
            continue
        L = r["text"].split("\n"); y = json.loads(r["line_labels"]); U = set(json.loads(r["unchanged_ai_line_indices"]))
        ids = [t[:args.line_max] for t in tok(L, add_special_tokens=False)["input_ids"]]
        arts.append(dict(ids=ids, y=y, w=[0.0 if k in U else 1.0 for k in range(len(L))]))
    return arts


def windows(a, ai):
    """Yield (input_ids, token_line_index, line_indices) windows covering all lines of article ai."""
    n, out, start = len(a["ids"]), [], 0
    while True:
        toks, tl, lines, k = [CLS], [-1], [], start
        while k < n and len(toks) + len(a["ids"][k]) + 1 <= args.maxlen:
            toks += a["ids"][k] + [SEP]; tl += [len(lines)] * len(a["ids"][k]) + [-1]; lines.append(k); k += 1
        out.append((toks, tl, lines, ai))
        if k >= n:
            return out
        start = max(start + 1, start + len(lines) // 2)


data = {s: load(f"data/plcm_v8_{s}.csv") for s in IDS}
if args.train_csv or args.exclude_provider:
    data["train"] = load(args.train_csv or "data/plcm_v8_train.csv", args.exclude_provider)
if args.layout_dir:
    for s in ("validation", "test"):
        data[f"{s}_layout"] = load(os.path.join(args.layout_dir, f"plcm_v8_layout_{s}.csv"))
PERTURB = sorted(glob.glob(os.path.join(args.perturb_dir, "*.csv"))) if args.perturb_dir else []
for p in PERTURB:
    data["perturb_" + os.path.basename(p)[:-4]] = load(p)
W ={s: [w for ai, a in enumerate(arts) for w in windows(a, ai)] for s, arts in data.items()}
print({s: (len(data[s]), len(W[s])) for s in W}, vars(args), flush=True)


class Tagger(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(args.model); H = self.enc.config.hidden_size
        if args.head == "ctx":   # line vs window mean (contrast) + a BiLSTM over the window's lines, learned with the encoder
            self.drop = nn.Dropout(0.1)
            self.lstm = nn.LSTM(2 * H, 256, batch_first=True, bidirectional=True)
            self.head = nn.Linear(512, 1)
        else:
            self.head = nn.Linear(H, 1)

    def forward(self, ids, mask, tl, nlines):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state.float()     # B x T x H
        B, T, H = h.shape; maxl = int(nlines.max())
        seg = torch.where(tl >= 0, tl + torch.arange(B, device=ids.device)[:, None] * maxl, B * maxl)
        sums = torch.zeros(B * maxl + 1, H, device=ids.device).index_add_(0, seg.view(-1), h.view(-1, H))
        cnt = torch.zeros(B * maxl + 1, device=ids.device).index_add_(0, seg.view(-1), torch.ones(B * T, device=ids.device))
        rep = (sums[:-1] / cnt[:-1].clamp(min=1)[:, None]).view(B, maxl, H)
        if args.head == "ctx":
            valid = (torch.arange(maxl, device=ids.device)[None, :] < nlines[:, None]).float()      # B x maxl
            mean = (rep * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)       # B x H
            x = self.drop(torch.cat([rep, rep - mean[:, None, :]], -1))
            packed = nn.utils.rnn.pack_padded_sequence(x, nlines.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.lstm(packed)
            rep = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=maxl)[0].float()
            rep = self.drop(rep)
        return self.head(rep).squeeze(-1)                                                # B x maxl logits


def batchify(ws, split):
    T = max(len(w[0]) for w in ws); L = max(len(w[2]) for w in ws); B = len(ws)
    ids = torch.full((B, T), PAD); mask = torch.zeros(B, T, dtype=torch.long); tl = torch.full((B, T), -1)
    y = torch.zeros(B, L); wt = torch.zeros(B, L)
    for b, (t, l, lines, ai) in enumerate(ws):
        ids[b, :len(t)] = torch.tensor(t); mask[b, :len(t)] = 1; tl[b, :len(l)] = torch.tensor(l)
        a = data[split][ai]
        for j, k in enumerate(lines):
            y[b, j] = a["y"][k]; wt[b, j] = a["w"][k]
    return ids, mask, tl, torch.tensor([len(w[2]) for w in ws]), y, wt


dev = "cuda"
model = Tagger().to(dev)
enc_p = list(model.enc.parameters()); enc_ids = {id(p) for p in enc_p}
head_p = [p for p in model.parameters() if id(p) not in enc_ids]
opt = torch.optim.AdamW([{"params": enc_p, "lr": args.lr}, {"params": head_p, "lr": args.head_lr or args.lr}], weight_decay=0.01)
nb = (len(W["train"]) + args.batch - 1) // args.batch; steps = nb * args.epochs
sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler("cuda")
ckpt = os.path.join(args.out, "checkpoint.pt"); start_ep = args.epochs if args.eval_only else 0
if args.eval_only:
    model.load_state_dict(torch.load(os.path.join(args.out, "model_state.pt"), map_location=dev))
elif os.path.exists(ckpt):
    st = torch.load(ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"])
    scaler.load_state_dict(st["scaler"]); start_ep = st["epoch"] + 1; print(f"resumed after epoch {st['epoch']}", flush=True)
bce = nn.BCEWithLogitsLoss(reduction="none")
t0 = time.time(); step = start_ep * nb; rng = random.Random(args.seed)
print(f"train windows {len(W['train'])}, steps {steps}", flush=True)
for ep in range(start_ep, args.epochs):
    model.train(); order = list(range(len(W["train"]))); rng.shuffle(order)
    for i in range(0, len(order), args.batch):
        ids, mask, tl, nl, y, wt = [x.to(dev) for x in batchify([W["train"][j] for j in order[i:i + args.batch]], "train")]
        with torch.autocast("cuda", dtype=torch.float16):
            logit = model(ids, mask, tl, nl)
        logit = logit.float()
        loss = (bce(logit, y) * wt).sum() / wt.sum().clamp(min=1)
        if args.span_loss:
            p = torch.sigmoid(logit); ai = y * wt; n_ai = ai.sum(1)
            miss = ((1 - p) * ai).sum(1); has = n_ai > 0
            if has.any():
                loss = loss + args.span_loss * ((miss[has] ** 2) / n_ai[has]).mean()
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); step += 1
        if step % 100 == 0:
            print(f"ep {ep} step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                "scaler": scaler.state_dict(), "epoch": ep}, ckpt)
    print(f"saved checkpoint after epoch {ep}", flush=True)
if not args.eval_only:
    torch.save(model.state_dict(), os.path.join(args.out, "model_state.pt"))


@torch.no_grad()
def predict(split):
    model.eval(); arts = data[split]
    acc = [np.zeros(len(a["y"])) for a in arts]; cnt = [np.zeros(len(a["y"])) for a in arts]
    ws = W[split]
    for i in range(0, len(ws), 32):
        chunk = ws[i:i + 32]
        ids, mask, tl, nl, _, _ = [x.to(dev) for x in batchify(chunk, split)]
        with torch.autocast("cuda", dtype=torch.float16):
            p = torch.sigmoid(model(ids, mask, tl, nl).float()).cpu().numpy()
        for b, (_, _, lines, ai) in enumerate(chunk):
            for j, k in enumerate(lines):
                acc[ai][k] += p[b, j]; cnt[ai][k] += 1
    assert all((c > 0).all() for c in cnt)
    return np.concatenate([a / c for a, c in zip(acc, cnt)])


def f1_auc(y, s, th):
    p = s >= th; tp = (y * p).sum(); f1 = 2 * tp / (y.sum() + p.sum())
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = y.sum()
    return round(float(f1), 4), round(float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))), 4)


if args.layout_dir:
    np.save(os.path.join(args.out, "val_layout_scores.npy"), predict("validation_layout"))
    np.save(os.path.join(args.out, "test_layout_scores.npy"), predict("test_layout"))
    print("saved T2 layout scores", flush=True)
for p in PERTURB:
    key = "perturb_" + os.path.basename(p)[:-4]
    np.save(os.path.join(args.out, f"{key}_scores.npy"), predict(key))
    print("saved", key, flush=True)
if args.eval_only:
    raise SystemExit(0)
yv = np.concatenate([np.array(a["y"], float) for a in data["validation"]]); sv = predict("validation")
yt = np.concatenate([np.array(a["y"], float) for a in data["test"]]); st_ = predict("test")
np.save(os.path.join(args.out, "val_scores.npy"), sv); np.save(os.path.join(args.out, "test_scores.npy"), st_)
th = max(np.quantile(sv, np.linspace(0.01, 0.99, 197)), key=lambda t: f1_auc(yv, sv, t)[0])
rep = {"args": vars(args), "threshold_from_validation": float(th), "validation_f1_auc": f1_auc(yv, sv, th),
       "test_f1_auc": f1_auc(yt, st_, th), "train_minutes": round((time.time() - t0) / 60, 1)}
json.dump(rep, open(os.path.join(args.out, "report.json"), "w"), indent=1)
print("REPORT_JSON " + json.dumps(rep), flush=True)
