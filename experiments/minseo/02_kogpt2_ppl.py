"""KoGPT2 token-probability features per line (Colab GPU, no training).

Three variants, each scored for validation and test:
  line  target line alone after the BOS token                       (no context)
  ctx   previous --k lines of the article, then the target line     (context)
  shuf  same as ctx, but "previous lines" come from a shuffled line order  (shuffled context)
Only the target line's tokens are scored. Per line and variant we keep:
  logppl  = -mean token log-prob (log perplexity)
  lp_std  = std of token log-probs, lp_min = smallest token log-prob
  top1, top10 = share of tokens that were the model's rank-1 / top-10 prediction (GLTR style)
  ntok    = number of scored tokens
Output: $PLCM_OUT/gpt2/features_{validation,test}.csv, one row per line in CSV order.
Train lines are not needed: every model that uses these features is fitted on validation (see 06).
Usage: python 02_kogpt2_ppl.py --k 2
"""
import argparse

import numpy as np
import pandas as pd
import torch
from transformers import GPT2LMHeadModel, PreTrainedTokenizerFast

import common

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="skt/kogpt2-base-v2")
ap.add_argument("--k", type=int, default=2, help="number of previous lines used as context")
ap.add_argument("--maxlen", type=int, default=256)
ap.add_argument("--tokens", type=int, default=4000, help="max (batch size x sequence length) per batch")
args = ap.parse_args()

dev = "cuda"
tok = PreTrainedTokenizerFast.from_pretrained(args.model, bos_token="</s>", eos_token="</s>", unk_token="<unk>",
                                              pad_token="<pad>", mask_token="<mask>")
model = GPT2LMHeadModel.from_pretrained(args.model).to(dev).eval()
BOS, PAD = tok.bos_token_id, tok.pad_token_id
FEATS = ["logppl", "lp_std", "lp_min", "top1", "top10", "ntok"]


def build(arts, variant, perms=None):
    """Token id sequences [BOS] + context + target, and where the target starts. CSV line order."""
    seqs, starts = [], []
    for d, a in enumerate(arts):
        lines = a["lines"]
        order = perms[d] if perms is not None else np.arange(len(lines))
        where = np.empty(len(order), int); where[order] = np.arange(len(order))
        for k in range(len(lines)):
            tgt = tok.encode(lines[k])[: args.maxlen - 1] or [tok.unk_token_id]
            ctx = []
            if variant != "line":
                i = where[k]
                prev = [lines[j] for j in order[max(0, i - args.k):i]]
                ctx = tok.encode("\n".join(prev) + "\n") if prev else []
                ctx = ctx[-(args.maxlen - 1 - len(tgt)):] if len(ctx) + len(tgt) + 1 > args.maxlen else ctx
            seqs.append([BOS] + ctx + tgt); starts.append(1 + len(ctx))
    return seqs, starts


@torch.no_grad()
def score(seqs, starts):
    out = np.zeros((len(seqs), len(FEATS)))
    order = list(np.argsort([len(s) for s in seqs]))  # length-sorted batches waste less padding
    batches, cur = [], []
    for i in order:  # cap batch size x length, because full-vocab log-probs are large (51k per token)
        if cur and (len(cur) + 1) * len(seqs[i]) > args.tokens:
            batches.append(cur); cur = []
        cur.append(i)
    batches.append(cur)
    for idx in batches:
        L = max(len(seqs[i]) for i in idx)
        ids = torch.full((len(idx), L), PAD); att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, :len(seqs[i])] = torch.tensor(seqs[i]); att[r, :len(seqs[i])] = 1
        ids, att = ids.to(dev), att.to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=ids, attention_mask=att).logits.float()
        logits = logits[:, :-1]
        nxt = ids[:, 1:]
        true_logit = logits.gather(-1, nxt[..., None])[..., 0]
        lp = true_logit - torch.logsumexp(logits, -1)  # same as log_softmax, without a second full-vocab copy
        rank = (logits > true_logit[..., None]).sum(-1) + 1
        for r, i in enumerate(idx):
            a, e = starts[i] - 1, len(seqs[i]) - 1  # predictions for target tokens
            v = lp[r, a:e].cpu().numpy(); rk = rank[r, a:e].cpu().numpy()
            out[i] = [-v.mean(), v.std(), v.min(), (rk == 1).mean(), (rk <= 10).mean(), len(v)]
    return out


common.download()
for split in ("validation", "test"):
    arts = common.load_articles(split)
    perms = common.shuffle_perms(arts)
    cols = {}
    for variant in ("line", "ctx", "shuf"):
        seqs, starts = build(arts, variant, perms if variant == "shuf" else None)
        f = score(seqs, starts)
        for j, name in enumerate(FEATS):
            cols[f"gpt2_{variant}_{name}"] = f[:, j]
        print(split, variant, "mean logppl", round(float(f[:, 0].mean()), 3), flush=True)
    pd.DataFrame(cols).to_csv(common.out_path("gpt2", f"features_{split}.csv"), index=False)
