"""Final-protocol line tagger for encoders (KoELECTRA) and decoders (Kanana-2 1.3B + LoRA). Colab / Kaggle GPU.

One script for the 4 cells of docs/Protocol.md section 3: {line only, whole article} x {D0, D1}.
The input formats follow experiments/jaemin so results are comparable with KLUE-RoBERTa:
  --input line     target line only (= klue_roberta_line_v2.py --context 0).
                   encoder: [CLS] line [SEP] -> sequence-classification head (2 classes), as in jaemin / 01.
                   decoder: [BOS] line [EOS] -> linear head on the hidden state of the last token (EOS).
  --input article  (= klue_roberta_article.py) the article is packed into windows of at most --maxlen tokens,
                   lines separated by SEP (encoder) or a newline token (decoder); long articles get windows that
                   move by about half a window. A line's representation is the mean of its token states, a linear
                   head gives one AI logit per line, lines in several windows get the mean score.
Training: AI lines identical to the original (unchanged_ai_line_indices) are dropped (line) or get zero loss
weight (article), as in jaemin. Evaluation uses every line.
Decoder: the base weights are frozen and LoRA adapters (peft, all linear layers) are trained with the head.
Weights stay in fp32 and the forward pass runs under fp16 autocast (T4 has no bf16).

Outputs in <out>/<name>_<input>_<data>_s<seed>/ :
  val_scores.npy, test_scores.npy (T1), val_layout_scores.npy, test_layout_scores.npy (T2), CSV line order
  report.json, train.log, model_trainable.pt (trained weights only: full model for encoders, LoRA + head for
  decoders), metrics.json (eval_protocol.py is called at the end)
Resume: checkpoint.pt is written every --ckpt_every steps and at each epoch end; running the same command again
continues from it. It is deleted once model_trainable.pt is written.

Usage:
  python 08_final_protocol.py --model monologg/koelectra-small-v3-discriminator --input line --data D0 --seed 1
  python 08_final_protocol.py --model kakaocorp/kanana-2-1.3b-base --input line --data D0 --seed 1
  add --limit 50 for a quick check on 50 articles per set (folder gets a _smoke suffix, no metrics.json)
"""
import argparse
import contextlib
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
import transformers
from transformers import (AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification,
                          AutoTokenizer, get_linear_schedule_with_warmup)

import common

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", default=None, help="model part of the folder name (default from --model)")
ap.add_argument("--input", required=True, choices=["line", "article"])
ap.add_argument("--data", required=True, choices=["D0", "D1"])
ap.add_argument("--seed", type=int, default=1, help="seed index 1, 2, 3 (s1 = 20261120, the seed used so far)")
ap.add_argument("--arch", default="auto", choices=["auto", "encoder", "decoder"])
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--batch", type=int, default=None)
ap.add_argument("--maxlen", type=int, default=None, help="max tokens per input (line) or per window (article)")
ap.add_argument("--line_max", type=int, default=128, help="article input: max tokens kept per line")
ap.add_argument("--lora_r", type=int, default=16)
ap.add_argument("--lora_alpha", type=int, default=32)
ap.add_argument("--grad_ckpt", type=int, default=None, help="gradient checkpointing (default: decoder article)")
ap.add_argument("--bucket", type=int, default=None, help="batch lines of similar length (default: decoder)")
ap.add_argument("--eval_batch", type=int, default=None)
ap.add_argument("--ckpt_every", type=int, default=500)
ap.add_argument("--limit", type=int, default=0, help="use only the first N articles of every set (smoke test)")
ap.add_argument("--out", default=common.OUT_DIR)
args = ap.parse_args()

# ---------------------------------------------------------------- settings
cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
if args.arch == "auto":
    archs = " ".join(getattr(cfg, "architectures", None) or [])
    args.arch = "decoder" if ("CausalLM" in archs or getattr(cfg, "is_decoder", False)) else "encoder"
DEC = args.arch == "decoder"
LINE = args.input == "line"
# defaults: encoder = jaemin / 2nd-round KoELECTRA settings, decoder = LoRA settings
default = {(False, True): dict(epochs=3, lr=5e-5, batch=32, maxlen=192, eval_batch=256),
           (False, False): dict(epochs=3, lr=5e-5, batch=8, maxlen=512, eval_batch=32),
           (True, True): dict(epochs=1, lr=1e-4, batch=32, maxlen=192, eval_batch=128),
           (True, False): dict(epochs=1, lr=1e-4, batch=4, maxlen=1024, eval_batch=8)}[(DEC, LINE)]
for k, v in default.items():
    if getattr(args, k) is None:
        setattr(args, k, v)
if args.grad_ckpt is None:
    args.grad_ckpt = int(DEC and not LINE)
if args.bucket is None:
    args.bucket = int(DEC)
if args.name is None:
    m = args.model.lower()
    args.name = ("koelectra-small" if "koelectra-small" in m else "kanana-2-1.3b" if "kanana-2-1.3b" in m
                 else args.model.rstrip("/").split("/")[-1])
SEED = 20261119 + args.seed
TRAIN_SPLIT = {"D0": "train", "D1": "train_D1"}[args.data]
EVAL_SETS = {"validation": "val_scores.npy", "test": "test_scores.npy",
             "layout_validation": "val_layout_scores.npy", "layout_test": "test_layout_scores.npy"}
run = f"{args.name}_{args.input}_{args.data}_s{args.seed}" + ("_smoke" if args.limit else "")
RUN_DIR = os.path.join(args.out, run)
os.makedirs(RUN_DIR, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if dev == "cuda" else contextlib.nullcontext
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
LOG = open(os.path.join(RUN_DIR, "train.log"), "a", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


# ---------------------------------------------------------------- data and tokens
tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
if DEC:
    START = [tok.bos_token_id] if tok.bos_token_id is not None else []
    END = [tok.eos_token_id]                                       # line input: pooled token
    SEP = tok("\n", add_special_tokens=False)["input_ids"] or END  # article input: line separator
else:
    START, END, SEP = [tok.cls_token_id], [tok.sep_token_id], [tok.sep_token_id]
# padding is masked out; decoders pad with EOS (a pad token added to a decoder tokenizer can lie outside the
# embedding table)
PAD = tok.eos_token_id if DEC else tok.pad_token_id
CAP = args.maxlen - len(START) - len(END) if LINE else args.line_max  # tokens kept per line

common.download((TRAIN_SPLIT,) + tuple(EVAL_SETS))


def load(split):
    arts = common.load_articles(split)
    arts = arts[:args.limit] if args.limit else arts
    for a in arts:
        a["ids"] = [t[:CAP] for t in tok(a["lines"], add_special_tokens=False)["input_ids"]]
    return arts


data = {s: load(s) for s in (TRAIN_SPLIT,) + tuple(EVAL_SETS)}


def line_items(arts, train):
    """Line input: (token ids, label, weight, article, line) per line in CSV order; train drops unchanged lines."""
    out = []
    for d, a in enumerate(arts):
        for k, (ids, y) in enumerate(zip(a["ids"], a["labels"])):
            if train and k in a["unchanged"]:
                continue
            out.append((START + ids + END, y, d, k))
    return out


def windows(a, d):
    """Article input: windows (token ids, token -> window line index, line indices, article) covering article d."""
    n, out, start = len(a["ids"]), [], 0
    while True:
        toks, tl, lines, k = list(START), [-1] * len(START), [], start
        while k < n and len(toks) + len(a["ids"][k]) + len(SEP) <= args.maxlen:
            toks += a["ids"][k] + SEP; tl += [len(lines)] * len(a["ids"][k]) + [-1] * len(SEP)
            lines.append(k); k += 1
        out.append((toks, tl, lines, d))
        if k >= n:
            return out
        start = max(start + 1, start + len(lines) // 2)


def items(split, train):
    if LINE:
        return line_items(data[split], train)
    return [w for d, a in enumerate(data[split]) for w in windows(a, d)]


def batchify(chunk, split):
    """Right-padded tensors. Line: ids, mask, y, w. Article: ids, mask, token line index, y, w."""
    B, T = len(chunk), max(len(c[0]) for c in chunk)
    ids = torch.full((B, T), PAD); mask = torch.zeros(B, T, dtype=torch.long)
    for b, c in enumerate(chunk):
        ids[b, :len(c[0])] = torch.tensor(c[0]); mask[b, :len(c[0])] = 1
    if LINE:
        y = torch.tensor([float(c[1]) for c in chunk]); return ids, mask, y, torch.ones(B)
    L = max(len(c[2]) for c in chunk)
    tl = torch.full((B, T), -1); y = torch.zeros(B, L); w = torch.zeros(B, L)
    for b, (t, l, lines, d) in enumerate(chunk):
        tl[b, :len(l)] = torch.tensor(l); a = data[split][d]
        for j, k in enumerate(lines):
            y[b, j] = a["labels"][k]; w[b, j] = 0.0 if k in a["unchanged"] else 1.0
    return ids, mask, tl, y, w


# ---------------------------------------------------------------- model
def load_backbone():
    kw = dict(trust_remote_code=True, dtype=torch.float32)
    if not DEC:
        return AutoModel.from_pretrained(args.model, **kw)
    try:
        m = AutoModel.from_pretrained(args.model, **kw)
    except (ValueError, KeyError):   # remote-code models may register only the CausalLM class
        lm = AutoModelForCausalLM.from_pretrained(args.model, **kw)
        m = lm.get_decoder() if hasattr(lm, "get_decoder") else lm.model
        del lm
    return m


def hidden(backbone, ids, mask):
    kw = dict(use_cache=False) if DEC else {}
    out = backbone(input_ids=ids, attention_mask=mask, **kw)
    return (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]).float()


class LineEncoder(nn.Module):
    """[CLS] line [SEP] with the model's own 2-class head; logit = l1 - l0 (sigmoid of it = softmax prob)."""
    def __init__(self):
        super().__init__()
        self.m = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2, dtype=torch.float32)

    def forward(self, ids, mask):
        lg = self.m(input_ids=ids, attention_mask=mask).logits.float()
        return lg[:, 1] - lg[:, 0]


class LineDecoder(nn.Module):
    """[BOS] line [EOS]; head on the hidden state of the last real token (inputs are right-padded)."""
    def __init__(self, backbone):
        super().__init__()
        self.backbone, self.head = backbone, nn.Linear(cfg.hidden_size, 1)

    def forward(self, ids, mask):
        h = hidden(self.backbone, ids, mask)
        last = mask.sum(1) - 1
        return self.head(h[torch.arange(len(ids), device=ids.device), last]).squeeze(-1)


class ArticleTagger(nn.Module):
    """Mean of each line's token states -> linear head (same as klue_roberta_article.py)."""
    def __init__(self, backbone):
        super().__init__()
        self.backbone, self.head = backbone, nn.Linear(cfg.hidden_size, 1)

    def forward(self, ids, mask, tl, maxl):
        h = hidden(self.backbone, ids, mask)                                   # B x T x H
        B, T, H = h.shape   # maxl = most lines in a window of the batch (a line can have no tokens)
        seg = torch.where(tl >= 0, tl + torch.arange(B, device=ids.device)[:, None] * maxl, B * maxl)
        sums = torch.zeros(B * maxl + 1, H, device=ids.device).index_add_(0, seg.view(-1), h.reshape(-1, H))
        cnt = torch.zeros(B * maxl + 1, device=ids.device).index_add_(0, seg.view(-1),
                                                                        torch.ones(B * T, device=ids.device))
        rep = (sums[:-1] / cnt[:-1].clamp(min=1)[:, None]).view(B, maxl, H)
        return self.head(rep).squeeze(-1)                                      # B x maxl logits


if LINE and not DEC:
    model = LineEncoder()
else:
    bb = load_backbone()
    if args.grad_ckpt:
        try:
            bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except ValueError as e:   # model does not support it: train without (more memory)
            args.grad_ckpt = 0; print("gradient checkpointing not available:", e, flush=True)
    if DEC and args.lora_r:
        from peft import LoraConfig, get_peft_model
        bb = get_peft_model(bb, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                                           target_modules="all-linear"))
    model = LineDecoder(bb) if LINE else ArticleTagger(bb)
model.to(dev)
n_total = sum(p.numel() for p in model.parameters())
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)


def forward(batch):
    if LINE:
        ids, mask, y, w = batch
        return model(ids, mask), y, w
    ids, mask, tl, y, w = batch
    return model(ids, mask, tl, y.shape[1]), y, w


# ---------------------------------------------------------------- train
train = items(TRAIN_SPLIT, True)


def epoch_batches(ep):
    """Batch index lists for epoch ep, the same every time (so a resumed run skips exactly the done batches)."""
    rng = random.Random(SEED * 100 + ep)
    order = list(range(len(train))); rng.shuffle(order)
    if args.bucket:   # sort inside chunks of 50 batches by length, then shuffle the batches
        size = args.batch * 50
        order = [i for c in range(0, len(order), size)
                 for i in sorted(order[c:c + size], key=lambda i: len(train[i][0]))]
    bs = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
    if args.bucket:
        rng.shuffle(bs)
    return bs


final_w = os.path.join(RUN_DIR, "model_trainable.pt")
ckpt = os.path.join(RUN_DIR, "checkpoint.pt")
trainable = [p for p in model.parameters() if p.requires_grad]
nb = (len(train) + args.batch - 1) // args.batch
steps = nb * args.epochs
log(f"{run}: arch {args.arch}, params {n_total / 1e6:.1f}M (trainable {n_train / 1e6:.2f}M), "
    f"train {'lines' if LINE else 'windows'} {len(train)}, steps {steps}, device {dev}", vars(args))


def trainable_state():
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


t0 = time.time(); bad = 0
if os.path.exists(final_w):
    model.load_state_dict(torch.load(final_w, map_location=dev), strict=False)
    log("found model_trainable.pt, skipping training")
    train_min = json.load(open(os.path.join(RUN_DIR, "train_done.json")))["train_minutes"]
else:
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    start_ep, start_b, spent = 0, 0, 0.0
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"], strict=False); opt.load_state_dict(st["opt"])
        sch.load_state_dict(st["sch"]); scaler.load_state_dict(st["scaler"])
        start_ep, start_b, spent, bad = st["epoch"], st["batch"], st["minutes"], st["bad"]
        log(f"resumed at epoch {start_ep} batch {start_b}/{nb}")

    def save_ckpt(ep, b):
        torch.save(dict(model=trainable_state(), opt=opt.state_dict(), sch=sch.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep, batch=b, bad=bad,
                        minutes=spent + (time.time() - t0) / 60), ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    bce = nn.BCEWithLogitsLoss(reduction="none")
    step = start_ep * nb + start_b
    for ep in range(start_ep, args.epochs):
        model.train()
        bs = epoch_batches(ep)
        for bi in range(start_b if ep == start_ep else 0, nb):
            batch = [x.to(dev) for x in batchify([train[i] for i in bs[bi]], TRAIN_SPLIT)]
            with amp():
                logit, y, w = forward(batch)
            loss = (bce(logit.float(), y) * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad()
            if not torch.isfinite(loss):   # fp16 overflow in the forward pass: skip this batch
                bad += 1
                if bad > 200:
                    raise SystemExit("more than 200 non-finite losses: lower --lr or check fp16 overflow")
            else:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0); scaler.step(opt); scaler.update()
            sch.step(); step += 1
            if step % 100 == 0 or step == 20:
                el = spent * 60 + time.time() - t0
                done = step - (start_ep * nb + start_b)
                eta = (time.time() - t0) / max(done, 1) * (steps - step) / 60
                log(f"ep {ep} step {step}/{steps} loss {loss.item():.4f} {el / 60:.1f}min, "
                    f"left about {eta:.0f}min, skipped {bad}")
            if step % args.ckpt_every == 0:
                save_ckpt(ep, bi + 1)
        save_ckpt(ep + 1, 0)
        log(f"saved checkpoint after epoch {ep}")
    train_min = round(spent + (time.time() - t0) / 60, 1)
    torch.save(trainable_state(), final_w)
    json.dump(dict(train_minutes=train_min, nonfinite_skipped=bad), open(os.path.join(RUN_DIR, "train_done.json"), "w"))
    if os.path.exists(ckpt):
        os.remove(ckpt)


# ---------------------------------------------------------------- predict
@torch.no_grad()
def predict(split):
    """AI probability per line in CSV order. Inputs are sorted by length to cut padding, then put back."""
    model.eval(); arts = data[split]; its = items(split, False)
    order = sorted(range(len(its)), key=lambda i: len(its[i][0]))
    if LINE:
        out = np.zeros(len(its))
        for c in range(0, len(order), args.eval_batch):
            idx = order[c:c + args.eval_batch]
            batch = [x.to(dev) for x in batchify([its[i] for i in idx], split)]
            with amp():
                logit, _, _ = forward(batch)
            out[idx] = torch.sigmoid(logit.float()).cpu().numpy()
        return out
    acc = [np.zeros(len(a["labels"])) for a in arts]; cnt = [np.zeros(len(a["labels"])) for a in arts]
    for c in range(0, len(order), args.eval_batch):
        chunk = [its[i] for i in order[c:c + args.eval_batch]]
        batch = [x.to(dev) for x in batchify(chunk, split)]
        with amp():
            logit, _, _ = forward(batch)
        p = torch.sigmoid(logit.float()).cpu().numpy()
        for b, (_, _, lines, d) in enumerate(chunk):
            for j, k in enumerate(lines):
                acc[d][k] += p[b, j]; cnt[d][k] += 1
    assert all((c > 0).all() for c in cnt), "a line was not covered by any window"
    return np.concatenate([a / c for a, c in zip(acc, cnt)])


t1 = time.time()
for split, fname in EVAL_SETS.items():
    s = predict(split)
    np.save(os.path.join(RUN_DIR, fname), s)
    log(f"saved {fname}: {len(s)} lines")
pred_min = round((time.time() - t1) / 60, 1)

done = json.load(open(os.path.join(RUN_DIR, "train_done.json")))
rep = dict(run=run, args=vars(args), seed_value=SEED, train_file=f"plcm_v8_{TRAIN_SPLIT}.csv",
           arch=args.arch, model_params_million=round(n_total / 1e6, 2),
           trainable_params_million=round(n_train / 1e6, 3),
           lora=dict(r=args.lora_r, alpha=args.lora_alpha, dropout=0.05, target="all-linear") if DEC and args.lora_r
           else None,
           max_input_tokens=args.maxlen, max_tokens_per_line=CAP,
           train_items=len(train), train_steps=steps, train_minutes=train_min, predict_minutes=pred_min,
           nonfinite_skipped=done["nonfinite_skipped"],
           gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
           torch=torch.__version__, transformers=transformers.__version__)
with open(os.path.join(RUN_DIR, "report.json"), "w", encoding="utf-8") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)
log("REPORT", json.dumps(rep, ensure_ascii=False))

if args.limit:
    log("smoke test (--limit): score files are partial, metrics.json is not made")
else:
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([sys.executable, os.path.join(here, "eval_protocol.py"), "--run", RUN_DIR],
                       capture_output=True, text=True)
    log(r.stdout.strip()); r.returncode and log(r.stderr.strip())
