"""Okt morphological analysis of every line, cached once for both members.

Settings follow the course (03_bag_of_words §6): Okt.morphs with default options.
Unlike the practice notebook we do NOT remove stop words or punctuation:
function words, endings and punctuation are style signals for AI-vs-human.
"""
import pickle
import time

import pandas as pd
from konlpy.tag import Okt

from common import DATA, CACHE

df = pd.read_csv(DATA / "plcm_v8_all.csv", dtype=str, keep_default_na=False)
okt = Okt()
t0 = time.time()
tokens = {}
for i, r in enumerate(df.itertuples()):
    tokens[r.source_id] = [okt.morphs(line) for line in r.text.split("\n")]
    if i % 1000 == 0:
        print(i, f"{time.time() - t0:.0f}s", flush=True)
with open(CACHE / "okt_tokens.pkl", "wb") as f:
    pickle.dump(tokens, f)
print("done", len(tokens), f"{time.time() - t0:.0f}s")
