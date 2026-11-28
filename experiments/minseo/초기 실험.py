"""
초기 실험: we 전략 데이터로 사람 글 vs AI 글 문서 단위 탐지

Colab 노트북(trial1_261102)의 코드 셀을 순서대로 옮긴 스크립트다.
결과 해석과 표는 같은 폴더의 `초기 실험.md`에 정리되어 있다.

구조
  단계 0. 데이터 불러오기와 기본 확인
  단계 1. 문체 피처 26개 추출 (Kiwi 형태소 분석)
  단계 2. 사람 vs AI 쌍별 검정 (Wilcoxon, 효과크기 dz), AI 모델별 히트맵
  단계 3. 분류 (A: 전체 피처 / B: 형식 피처 2개 제외)
      validation AUC로 하이퍼파라미터 선택 -> train+validation 재학습 -> test 평가 -> 피처 중요도
  단계 4. 원문 형식, 기호 차이 탐색
  단계 5. 통제 실험
      통제 1: 텍스트 정규화(줄바꿈, 메타 표기, 기호, 잘린 문장) + 쌍별 글 길이 맞춤
      통제 2: 통제된 텍스트로 피처 재추출
      통제 3: 쌍별 검정 + 분류 (C: 통제 후 전체 25개 / D: 문장부호 밀도 4개 제외)
      통제 4: 가장 엄격한 세트 E (D에서 문장 길이 3개, 숫자 피처 2개 추가 제외, 16개)

실행 환경: Google Colab (Drive 마운트). 필요 패키지: kiwipiepy, scikit-learn, scipy, seaborn
"""
try:
    from IPython.display import display
except ImportError:
    display = print


# ======================================================================
# 단계 0. 데이터 불러오기와 기본 확인
# ======================================================================

from google.colab import drive
drive.mount("/content/drive")

import pandas as pd
import numpy as np

df = pd.read_csv("/content/drive/MyDrive/비정형데이터분석_팀플_PLCM/we_mapped.csv")

display(df.head(2))

display(df["ai_model"].unique())

# [1] 데이터 기본 구조
print("shape:", df.shape)
print("columns:", df.columns.tolist())

# [2] 라벨 방향 확인: 같은 pair_id의 label 0 / label 1 텍스트를 나란히 출력
print("\nlabel 분포:")
print(df["label"].value_counts())

sample_pair = df["pair_id"].iloc[0]
for _, row in df[df["pair_id"] == sample_pair].sort_values("label").iterrows():
    print(f"\n[label={row['label']}] ai_model={row['ai_model']}")
    print(row["text"][:300])

# [3] AI 모델별 label 분포 (사람 행에도 ai_model 값이 붙어 있는지 확인)
print("\nai_model x label:")
print(pd.crosstab(df["ai_model"], df["label"], margins=True))

# ======================================================================
# 단계 1. 문체 피처 추출
# ======================================================================

# 필요 패키지: pip install kiwipiepy

import re
import numpy as np
import pandas as pd
from collections import Counter
from kiwipiepy import Kiwi
from tqdm.auto import tqdm

kiwi = Kiwi(num_workers=-1)  # -1: 사용 가능한 CPU 코어를 모두 사용 (0은 단일 스레드)

# ---------- 정규식 패턴 ----------
PUNCT = {
    "comma":  re.compile(r","),
    "quote":  re.compile(r"[\"“”'‘’]"),
    "paren":  re.compile(r"[()\[\]]"),
    "middot": re.compile(r"[·ㆍ]"),
    "digit":  re.compile(r"\d"),
}
CONJ = re.compile(r"또한|한편|이에 따라|특히|이와 함께|아울러|따라서|그러나|하지만|뿐만 아니라")
QUOTE_VERB = re.compile(r"고\s*(?:밝혔|말했|전했|설명했|강조했|덧붙였|지적했)")

# 품사 그룹 (Kiwi 태그 접두어 기준)
POS_GROUPS = {
    "noun":     ("NNG", "NNB", "NR", "NP"),
    "propn":    ("NNP",),
    "verb":     ("VV",),
    "adj":      ("VA",),
    "adv":      ("MAG",),
    "conj_adv": ("MAJ",),
    "josa":     ("J",),
    "eomi":     ("E",),
    "foreign":  ("SL",),
    "number":   ("SN",),
    "hanja":    ("SH",),
}

def mattr(seq, w=50):
    """이동 평균 TTR: 길이 w 창을 한 칸씩 밀며 TTR을 구해 평균"""
    n = len(seq)
    if n == 0:
        return np.nan
    if n <= w:
        return len(set(seq)) / n
    cnt = Counter(seq[:w])
    types = len(cnt)
    total = types
    for i in range(w, n):
        out_tok, in_tok = seq[i - w], seq[i]
        cnt[out_tok] -= 1
        if cnt[out_tok] == 0:
            types -= 1
        if cnt[in_tok] == 0:
            types += 1
        cnt[in_tok] += 1
        total += types
    return total / (n - w + 1)

def text_features(text, tokens):
    f = {}
    nchar = len(re.sub(r"\s", "", text))
    per1k = 1000 / max(nchar, 1)
    f["n_chars_nospace"] = nchar  # 감사/길이 구간용, 예측 피처로는 사용하지 않음

    # 문단: 빈 줄이 아닌 줄 단위
    paras = [p for p in text.split("\n") if p.strip()]
    f["para_len_mean"] = nchar / max(len(paras), 1)

    # 문장: Kiwi 토큰의 sent_position으로 묶어서 글자 길이 계산
    sents = {}
    for t in tokens:
        sents.setdefault(t.sent_position, []).append(t)
    sent_lens = np.array([s[-1].end - s[0].start for s in sents.values()]) if sents else np.array([0])
    n_sent = max(len(sents), 1)
    f["sent_len_mean"] = sent_lens.mean()
    f["sent_len_std"] = sent_lens.std()
    f["sent_len_cv"] = sent_lens.std() / sent_lens.mean() if sent_lens.mean() > 0 else np.nan

    # 구두점, 숫자 밀도 (1000자당)
    for k, p in PUNCT.items():
        f[f"{k}_per1k"] = len(p.findall(text)) * per1k

    # 접속 표현, 인용 동사 (문장당)
    f["conj_per_sent"] = len(CONJ.findall(text)) / n_sent
    f["quote_verb_per_sent"] = len(QUOTE_VERB.findall(text)) / n_sent

    # 품사 비율 (전체 형태소 대비)
    tags = [t.tag for t in tokens]
    n_tok = max(len(tags), 1)
    for name, prefixes in POS_GROUPS.items():
        f[f"pos_{name}"] = sum(tag.startswith(prefixes) for tag in tags) / n_tok

    # 종결어미(EF): 문장당 개수, 서로 다른 종결어미 비율
    efs = [t.form for t in tokens if t.tag == "EF"]
    f["ef_per_sent"] = len(efs) / n_sent
    f["ef_type_ratio"] = len(set(efs)) / len(efs) if efs else np.nan

    # 어휘 다양성 (MATTR): 전체 형태소 / 내용어(명사, 동사, 형용사, 부사)
    f["mattr_all"] = mattr([t.form for t in tokens])
    f["mattr_content"] = mattr([t.form for t in tokens if t.tag.startswith(("NN", "VV", "VA", "MAG"))])
    return f

# ---------- 전체 텍스트에 적용 ----------
texts = df["text"].fillna("").tolist()
rows = [text_features(txt, toks)
        for txt, toks in tqdm(zip(texts, kiwi.tokenize(texts)), total=len(texts))]

feat = pd.DataFrame(rows)
feat_df = pd.concat([df[["pair_id", "split", "label", "ai_model"]].reset_index(drop=True), feat], axis=1)
feat_df.to_csv("/content/we_features.csv", index=False)  # 재계산 방지용 임시 저장

FEATURES = [c for c in feat.columns if c != "n_chars_nospace"]
print(feat_df.shape)
display(feat_df.groupby("label")[FEATURES + ["n_chars_nospace"]].mean().T.rename(columns={0: "human(0)", 1: "AI(1)"}))


# ======================================================================
# 단계 2. 쌍별 검정
# ======================================================================

#### 사람 vs AI 전체 비교 (쌍별 검정)
from scipy.stats import wilcoxon

# pair_id 기준으로 사람(0)과 AI(1) 행을 같은 순서로 정렬
h = feat_df[feat_df["label"] == 0].set_index("pair_id")
a = feat_df[feat_df["label"] == 1].set_index("pair_id").loc[h.index]

def paired_stats(h, a, features):
    """피처별로 (AI - 사람) 쌍별 차이를 구하고 Wilcoxon 부호순위 검정"""
    res = []
    for col in features:
        d = (a[col] - h[col]).dropna()
        if len(d) < 10 or (d == 0).all():
            continue
        _, p = wilcoxon(d)
        res.append({
            "feature": col,
            "human_median": h[col].median(),
            "ai_median": a[col].median(),
            "diff_median": d.median(),
            "dz": d.mean() / d.std(ddof=1),   # 효과크기 (Cohen's dz), 양수면 AI 쪽이 큼
            "ai_higher_rate": (d > 0).mean(), # AI 값이 더 큰 쌍의 비율
            "p": p,
            "n_pairs": len(d),
        })
    out = pd.DataFrame(res)
    out["p_bonf"] = (out["p"] * len(out)).clip(upper=1)  # 다중비교 보정
    return out.sort_values("dz", key=abs, ascending=False).reset_index(drop=True)

overall = paired_stats(h, a, FEATURES)

# 길이 교란 확인: 각 피처와 글자 수의 상관 (사람, AI 따로)
overall["corr_len_human"] = [h[f].corr(h["n_chars_nospace"], method="spearman") for f in overall["feature"]]
overall["corr_len_ai"]    = [a[f].corr(a["n_chars_nospace"], method="spearman") for f in overall["feature"]]

display(overall.round(4))

#### 사람 vs AI, AI 모델별 비교
import matplotlib.pyplot as plt
import seaborn as sns

# 같은 쌍의 사람 행에도 ai_model이 붙어 있으므로 모델별로 쌍을 묶어 같은 검정 반복
results = []
for model_name, grp in h.groupby("ai_model"):
    s = paired_stats(h.loc[grp.index], a.loc[grp.index], FEATURES)
    s["ai_model"] = model_name
    results.append(s)
by_model = pd.concat(results, ignore_index=True)

# 모델 x 피처 효과크기(dz) 히트맵, 피처 순서는 전체 비교의 효과크기 순
pivot = (by_model.pivot(index="feature", columns="ai_model", values="dz")
                 .reindex(overall["feature"]))
plt.figure(figsize=(16, 9))
sns.heatmap(pivot, cmap="RdBu_r", center=0, vmin=-2, vmax=2,
            annot=True, fmt=".1f", annot_kws={"size": 7})
plt.title("Effect size dz (AI - human) by AI model, we strategy")
plt.tight_layout()
plt.show()

# 모델 간 편차가 큰 피처 (모델별 dz의 표준편차 순)
display(pivot.std(axis=1).sort_values(ascending=False).round(3).to_frame("dz_std_across_models"))


# ======================================================================
# 단계 3. 분류
# ======================================================================

#### [분류 1] 데이터 준비
print(feat_df["split"].value_counts())

VAL_NAME = [s for s in feat_df["split"].unique() if str(s).startswith("val")][0]
train_df = feat_df[feat_df["split"] == "train"].reset_index(drop=True)
val_df   = feat_df[feat_df["split"] == VAL_NAME].reset_index(drop=True)
test_df  = feat_df[feat_df["split"] == "test"].reset_index(drop=True)

# 피처 세트 A: 전체 / B: 형식 영향이 의심되는 2개(para_len_mean, paren_per1k) 제외
FEATURE_SETS = {
    "A_all": FEATURES,
    "B_no_format": [f for f in FEATURES if f not in ("para_len_mean", "paren_per1k")],
}
for name, cols in FEATURE_SETS.items():
    print(name, len(cols), "features")
print("train / val / test rows:", len(train_df), len(val_df), len(test_df))
#### [분류 2] 모델 학습과 validation 비교
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

SEED = 20261006

def build_model(kind, params):
    """결측치는 train 중앙값으로 채우고, 로지스틱 회귀는 표준화까지 포함한 파이프라인"""
    if kind == "LogReg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=3000, **params))
    return make_pipeline(SimpleImputer(strategy="median"),
                         HistGradientBoostingClassifier(random_state=SEED, **params))

# 하이퍼파라미터 후보
PARAM_GRID = {
    "LogReg": [{"C": c} for c in (0.01, 0.1, 1, 10)],
    "HGB": [{"learning_rate": lr, "max_leaf_nodes": m, "max_iter": 400}
            for lr in (0.05, 0.1) for m in (15, 31, 63)],
}

def pair_accuracy(frame, prob):
    """같은 pair_id에서 AI 글(1)의 예측 확률이 사람 글(0)보다 높은 쌍의 비율"""
    w = (frame[["pair_id", "label"]].assign(prob=prob)
         .pivot(index="pair_id", columns="label", values="prob").dropna())
    return (w[1] > w[0]).mean()

def evaluate(frame, prob):
    pred = (prob >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(frame["label"], pred),
        "f1": f1_score(frame["label"], pred),
        "auc": roc_auc_score(frame["label"], prob),
        "pair_acc": pair_accuracy(frame, prob),
    }

val_rows = []
for set_name, cols in FEATURE_SETS.items():
    for kind, grid in PARAM_GRID.items():
        for params in grid:
            m = build_model(kind, params).fit(train_df[cols], train_df["label"])
            prob = m.predict_proba(val_df[cols])[:, 1]
            val_rows.append({"feature_set": set_name, "model": kind, "params": params,
                             **evaluate(val_df, prob)})
val_res = pd.DataFrame(val_rows)

# (피처 세트, 모델)마다 validation AUC가 가장 높은 하이퍼파라미터 선택
best = val_res.loc[val_res.groupby(["feature_set", "model"])["auc"].idxmax()].reset_index(drop=True)
display(best.round(4))

# ===== [분류 3] test 평가와 세부 분석 =====
from sklearn.metrics import confusion_matrix

# 최종 모델은 선택된 하이퍼파라미터로 train+validation 전체에 재학습
trval_df = pd.concat([train_df, val_df], ignore_index=True)

test_rows, final_models, test_probs = [], {}, {}
for _, r in best.iterrows():
    cols = FEATURE_SETS[r["feature_set"]]
    m = build_model(r["model"], r["params"]).fit(trval_df[cols], trval_df["label"])
    prob = m.predict_proba(test_df[cols])[:, 1]
    key = (r["feature_set"], r["model"])
    final_models[key], test_probs[key] = m, prob
    test_rows.append({"feature_set": r["feature_set"], "model": r["model"], **evaluate(test_df, prob)})
test_res = pd.DataFrame(test_rows)
print("[test 성능]")
display(test_res.round(4))

# 세부 분석 대상: 형식 피처를 뺀 B 세트 중 validation AUC가 더 높은 모델
b_best = best[best["feature_set"] == "B_no_format"].sort_values("auc", ascending=False).iloc[0]
KEY = ("B_no_format", b_best["model"])
prob = test_probs[KEY]
pred = (prob >= 0.5).astype(int)
print("세부 분석 모델:", KEY)

# (1) 혼동행렬
cm = pd.DataFrame(confusion_matrix(test_df["label"], pred),
                  index=["actual human(0)", "actual AI(1)"], columns=["pred human", "pred AI"])
print("[혼동행렬]")
display(cm)

# (2) AI 모델별 성능 (사람 글에도 짝지어진 ai_model이 붙어 있음)
by_gen = []
for g, idx in test_df.groupby("ai_model").groups.items():
    sub = test_df.loc[idx]
    by_gen.append({"ai_model": g, "n_pairs": len(sub) // 2, **evaluate(sub, prob[idx])})
by_gen = pd.DataFrame(by_gen).sort_values("auc").reset_index(drop=True)
print("[AI 모델별 test 성능]")
display(by_gen.round(3))

# (3) 길이 구간별 성능 (공백 제외 글자 수 4분위)
test_df["len_bin"] = pd.qcut(test_df["n_chars_nospace"], 4)
by_len = []
for b, idx in test_df.groupby("len_bin", observed=True).groups.items():
    y_sub, p_sub = test_df.loc[idx, "label"], prob[idx]
    by_len.append({
        "len_bin": str(b), "n": len(idx),
        "ai_share": y_sub.mean(),   # 구간 안 AI 글 비율
        "accuracy": accuracy_score(y_sub, (p_sub >= 0.5).astype(int)),
        "auc": roc_auc_score(y_sub, p_sub) if y_sub.nunique() == 2 else np.nan,
    })
by_len = pd.DataFrame(by_len)
print("[길이 구간별 test 성능]")
display(by_len.round(3))
# ===== [분류 4] 피처 중요도 (B 세트) =====
from sklearn.inspection import permutation_importance
cols_b = FEATURE_SETS["B_no_format"]

# (1) 로지스틱 회귀 계수: 표준화된 피처가 1 표준편차 커질 때 AI 쪽 로그오즈 변화 (양수면 AI 방향)
lr_model = final_models[("B_no_format", "LogReg")]
coef = pd.Series(lr_model[-1].coef_[0], index=cols_b, name="logreg_coef")

# (2) permutation importance: 피처 하나를 무작위로 섞었을 때 test AUC가 얼마나 떨어지는지
hgb_model = final_models[("B_no_format", "HGB")]
pi = permutation_importance(hgb_model, test_df[cols_b], test_df["label"], scoring="roc_auc",
                            n_repeats=5, random_state=SEED, n_jobs=-1)
perm = pd.Series(pi.importances_mean, index=cols_b, name="hgb_perm_auc_drop")

imp = pd.concat([coef, perm], axis=1).sort_values("hgb_perm_auc_drop", ascending=False)
display(imp.round(4))


# ======================================================================
# 단계 4. 원문 형식, 기호 차이 탐색
# ======================================================================

# [탐색] 사람/AI 텍스트의 형식, 기호 차이 확인
import re, unicodedata
from collections import Counter
import pandas as pd, numpy as np
import os
print(os.path.exists("/content/drive/MyDrive"))
df = pd.read_csv("/content/drive/MyDrive/비정형데이터분석_팀플_PLCM/we_mapped.csv")
print(df.shape)
chk = {
 "newline": r"\n", "blankline": r"\n\s*\n", "md_bold": r"\*\*", "md_head": r"(?m)^\s*#{1,6}\s",
 "bullet": r"(?m)^\s*(?:[-*•·▶■□○●]|\d+[.)])\s", "photo": r"\(사진[^)]*\)|\[사진[^\]]*\]",
 "reporter": r"[가-힣]{2,4}\s?기자", "email": r"[\w.]+@[\w.]+", "url": r"https?://|www\.",
 "eq_agency": r"=\s?[가-힣]+(?:뉴스|일보|신문)", "curly_q": r"[“”‘’]", "straight_q": r"[\"']",
 "ellipsis": r"…|\.\.\.", "tilde": r"~", "hanja": r"[\u4e00-\u9fff]", "nbsp": r"\u00a0",
 "fullwidth": r"[\uff01-\uff5e]", "bracket_sq": r"[\[\]]", "angle": r"[<>〈〉《》「」『』]", "dash": r"[―-–]",
}
rows = []
for lab in (0, 1):
    s = df[df["label"] == lab]["text"].fillna("")
    rows.append({k: round(s.str.contains(v, regex=True).mean(), 3) for k, v in chk.items()})
display(pd.DataFrame(rows, index=["human", "ai"]).T)
# 문자 종류 비교 (한글, 영숫자, 공백 제외)
def other_chars(lab):
    c = Counter()
    for t in df[df["label"] == lab]["text"].fillna(""):
        c.update(ch for ch in t if not (ch.isalnum() or ch.isspace() or "가" <= ch <= "힣"))
    return c
ch, ca = other_chars(0), other_chars(1)
keys = sorted(set(ch) | set(ca), key=lambda k: -(ch[k] + ca[k]))[:40]
display(pd.DataFrame({"human": [ch[k] for k in keys], "ai": [ca[k] for k in keys]}, index=[repr(k) for k in keys]).T)
# 끝이 문장 종결로 끝나는지
for lab in (0, 1):
    s = df[df["label"] == lab]["text"].fillna("").str.strip()
    print(lab, "끝이 다./요./?/! 로 끝나는 비율:", round(s.str.contains(r"[.?!\"”']$").mean(), 3))
print(df[df["label"]==0]["text"].iloc[5][:400]); print("-----"); print(df[df["label"]==1]["text"].iloc[5][:400])


# ======================================================================
# 단계 5. 통제 실험
# ======================================================================

# ===== [통제 1] 텍스트 정규화 + 쌍별 길이 맞춤 =====
# 구조: (1) 문자 통일 -> (2) 줄 단위 정리(사진 설명, 소제목, 목록 기호 제거) -> (3) 줄바꿈 제거
#       -> (4) 기사 메타 표기 제거(바이라인, 이메일, URL, 대괄호 머리표) -> (5) 허용 문자 외 기호 제거
#       -> (6) 끝의 잘린 문장 제거 -> (7) 같은 pair_id 두 글을 문장 단위로 잘라 길이 맞춤
import re, unicodedata
import numpy as np
import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/비정형데이터분석_팀플_PLCM/we_mapped.csv")

# (1) 같은 역할의 문자를 하나로 통일 (따옴표, 괄호형 따옴표, 가운뎃점, 대시, 말줄임표, 공백)
CHAR_MAP = str.maketrans({
    "“": '"', "”": '"', "„": '"', "″": '"', "‘": "'", "’": "'", "`": "'", "′": "'",
    "「": "'", "」": "'", "『": "'", "』": "'", "〈": "'", "〉": "'", "《": "'", "》": "'",
    "<": "'", ">": "'",
    "ㆍ": "·", "‧": "·", "∙": "·", "•": "·", "・": "·",
    "―": "-", "-": "-", "–": "-", "…": "...", " ": " ", "​": "",
})

# (2) 사진 설명, 소제목, 목록으로 쓰이는 줄머리 기호
CAPTION_HEAD = re.compile(r"^[▲△▶▷►■□◆◇●○◎☞※★☆▣◈#*\-]")
NUM_BULLET = re.compile(r"^\d{1,2}[.)]\s+")

# (4) 기사 메타 표기: 글 내용이 아니라 매체 형식이라 지움
INLINE_DROP = [
    re.compile(r"\((?:사진|그래픽|자료|출처|제공|영상)[^)]{0,40}\)"),   # (사진=OO), (자료: OO)
    re.compile(r"\([^()]{0,20}=[^()]{0,20}\)"),                         # (서울=연합뉴스)
    re.compile(r"\[[^\]]{0,40}\]"),                                     # [OO일보 OOO 기자], [사진]
    re.compile(r"(?:(?<=\s)|^)[가-힣]{2,4}\s?(?:기자|특파원)(?=\s|=|$|[.,])\s?=?"),  # OOO 기자
    re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),                         # 이메일
    re.compile(r"(?:https?://|www\.)\S+"),                               # URL
    re.compile(r"\*\*|__"),                                              # 마크다운 굵게
]

# (5) 남길 문자: 한글, 영문, 숫자, 한자, 기본 문장부호
DISALLOWED = re.compile(r"[^가-힣ㄱ-ㅎㅏ-ㅣ0-9A-Za-z一-鿿\s.,?!'\"()·%~\-/:;+&°]")

# 문장 끝: . ? ! 뒤에 따옴표가 올 수 있고, 그 뒤가 공백이나 글 끝 (3.5 같은 소수점은 제외됨)
SENT_END = re.compile(r"[.?!]['\"]?(?=\s|$)")


def clean_text(t):
    t = t.translate(CHAR_MAP)
    t = unicodedata.normalize("NFKC", t)   # 전각 문자, ㎜, ℃ 등을 표준 문자로
    t = t.translate(CHAR_MAP)
    lines = []
    for ln in t.split("\n"):
        s = ln.strip()
        if not s or CAPTION_HEAD.match(s):
            continue
        s = NUM_BULLET.sub("", s)
        s = re.sub(r"^#{1,6}\s+", "", s)
        # 문장부호로 끝나지 않는 짧은 줄은 제목, 사진 설명으로 보고 제거
        if len(s) < 40 and not re.search(r"[.?!]['\"]?$", s):
            continue
        lines.append(s)
    t = " ".join(lines)                    # (3) 줄바꿈, 빈 줄을 모두 공백 하나로
    for p in INLINE_DROP:
        t = p.sub(" ", t)
    t = DISALLOWED.sub(" ", t)
    t = re.sub(r"\(\s*\)", " ", t)         # 내용이 지워져 남은 빈 괄호
    t = re.sub(r"\s+", " ", t).strip()
    ends = list(SENT_END.finditer(t))      # (6) 마지막 완결 문장까지만 남김
    return t[:ends[-1].end()].strip() if ends else ""


def split_sents(t):
    out, start = [], 0
    for m in SENT_END.finditer(t):
        out.append(t[start:m.end()].strip())
        start = m.end()
    return [s for s in out if s]


def nospace_len(s):
    return len(re.sub(r"\s", "", s))


def truncate_to(t, target):
    """문장 단위로 앞에서부터 붙여, 공백 제외 글자 수가 target에 가장 가까운 지점에서 자름"""
    sents = split_sents(t)
    best_k, best_gap, n = 1, None, 0
    for k, s in enumerate(sents, 1):
        n += nospace_len(s)
        gap = abs(n - target)
        if best_gap is None or gap < best_gap:
            best_k, best_gap = k, gap
        if n > target:
            break
    return " ".join(sents[:best_k])


df["text_clean"] = df["text"].fillna("").map(clean_text)

# (7) 쌍별 길이 맞춤: 두 글 중 짧은 쪽 길이를 목표로 긴 쪽을 문장 단위로 자름
wide = df.pivot(index="pair_id", columns="label", values="text_clean")
matched = {}
for pid, (t0, t1) in wide[[0, 1]].iterrows():
    target = min(nospace_len(t0), nospace_len(t1))
    matched[(pid, 0)] = truncate_to(t0, target) if nospace_len(t0) > target else t0
    matched[(pid, 1)] = truncate_to(t1, target) if nospace_len(t1) > target else t1
df["text_ctrl"] = [matched[(p, l)] for p, l in zip(df["pair_id"], df["label"])]
df["len_raw"] = df["text"].fillna("").map(nospace_len)
df["len_ctrl"] = df["text_ctrl"].map(nospace_len)
df["n_sent_ctrl"] = df["text_ctrl"].map(lambda t: len(split_sents(t)))

# 너무 짧아진 쌍 제외 (한쪽이라도 3문장 미만이거나 150자 미만)
bad = df.loc[(df["n_sent_ctrl"] < 3) | (df["len_ctrl"] < 150), "pair_id"].unique()
dfc = df[~df["pair_id"].isin(bad)].reset_index(drop=True)
print(f"제외된 쌍: {len(bad)} / {df['pair_id'].nunique()}, 남은 행: {len(dfc)}")

# ---------- 통제 확인 ----------
print("\n[길이] 라벨별 공백 제외 글자 수 (통제 전 -> 후)")
display(dfc.groupby("label")[["len_raw", "len_ctrl", "n_sent_ctrl"]].describe().T.round(1))
w = dfc.pivot(index="pair_id", columns="label", values="len_ctrl")
print("쌍 내 길이 차 (AI - 사람) 중앙값:", (w[1] - w[0]).median(),
      "| 절대 차 중앙값:", (w[1] - w[0]).abs().median(),
      "| 절대 차/길이 중앙값:", round(((w[1] - w[0]).abs() / w[[0, 1]].max(axis=1)).median(), 3))

chk = {
    "newline": r"\n", "md_bold": r"\*\*", "photo": r"사진\s?=|\(사진", "reporter": r"[가-힣]{2,4}\s?기자(?=\s|=|$)",
    "email": r"@", "url": r"https?://|www\.", "eq_agency": r"=\s?[가-힣]+(?:뉴스|일보|신문)",
    "curly_q": r"[“”‘’]", "bracket_sq": r"[\[\]]", "angle": r"[<>〈〉《》「」『』]",
    "caption_sym": r"[▲△▶▷►■□◆◇●○☞※★☆]", "fullwidth": r"[！-～]", "ellipsis_char": r"…",
    "ends_sentence": r"[.?!]['\"]?$",
}
rows = {}
for name, col in (("raw", "text"), ("ctrl", "text_ctrl")):
    for lab in (0, 1):
        s = dfc.loc[dfc["label"] == lab, col].fillna("")
        rows[f"{name}_{'human' if lab == 0 else 'ai'}"] = {k: round(s.str.contains(v, regex=True).mean(), 3) for k, v in chk.items()}
print("\n[형식/기호] 해당 패턴이 있는 글의 비율 (통제 전, 후)")
display(pd.DataFrame(rows))

ex = dfc[dfc["pair_id"] == dfc["pair_id"].iloc[10]].sort_values("label")
for _, r in ex.iterrows():
    print(f"\n[label={r['label']}] 원문 일부:\n{r['text'][:250]}\n[통제 후 일부]\n{r['text_ctrl'][:250]}")

# ===== [통제 2] 통제된 텍스트로 피처 재추출 =====
# 구조: 기존 피처 셀과 같은 함수에서 두 가지만 바꿈
#   - para_len_mean 제거 (줄바꿈을 모두 없앴으므로 의미 없음)
#   - 문장 길이를 다른 밀도 피처와 같은 공백 제외 글자 수 기준으로 계산
# 필요 패키지: pip install kiwipiepy
from collections import Counter
from kiwipiepy import Kiwi
from tqdm.auto import tqdm

kiwi = Kiwi(num_workers=-1)

PUNCT = {
    "comma": re.compile(r","),
    "quote": re.compile(r"[\"']"),          # 따옴표 종류는 통제 1에서 통일됨
    "paren": re.compile(r"[()]"),           # 대괄호는 통제 1에서 제거됨
    "middot": re.compile(r"·"),
    "digit": re.compile(r"\d"),
}
CONJ = re.compile(r"또한|한편|이에 따라|특히|이와 함께|아울러|따라서|그러나|하지만|뿐만 아니라")
QUOTE_VERB = re.compile(r"고\s*(?:밝혔|말했|전했|설명했|강조했|덧붙였|지적했)")
POS_GROUPS = {
    "noun": ("NNG", "NNB", "NR", "NP"), "propn": ("NNP",), "verb": ("VV",), "adj": ("VA",),
    "adv": ("MAG",), "conj_adv": ("MAJ",), "josa": ("J",), "eomi": ("E",),
    "foreign": ("SL",), "number": ("SN",), "hanja": ("SH",),
}


def mattr(seq, w=50):
    """이동 평균 TTR: 길이 w 창을 한 칸씩 밀며 TTR을 구해 평균"""
    n = len(seq)
    if n == 0:
        return np.nan
    if n <= w:
        return len(set(seq)) / n
    cnt = Counter(seq[:w])
    types = len(cnt)
    total = types
    for i in range(w, n):
        out_tok, in_tok = seq[i - w], seq[i]
        cnt[out_tok] -= 1
        if cnt[out_tok] == 0:
            types -= 1
        if cnt[in_tok] == 0:
            types += 1
        cnt[in_tok] += 1
        total += types
    return total / (n - w + 1)


def text_features_ctrl(text, tokens):
    f = {}
    nchar = nospace_len(text)
    per1k = 1000 / max(nchar, 1)
    f["n_chars_nospace"] = nchar           # 확인용, 예측 피처 아님

    sents = {}
    for t in tokens:
        sents.setdefault(t.sent_position, []).append(t)
    sent_lens = np.array([nospace_len(text[s[0].start:s[-1].end]) for s in sents.values()]) if sents else np.array([0])
    n_sent = max(len(sents), 1)
    f["sent_len_mean"] = sent_lens.mean()
    f["sent_len_std"] = sent_lens.std()
    f["sent_len_cv"] = sent_lens.std() / sent_lens.mean() if sent_lens.mean() > 0 else np.nan

    for k, p in PUNCT.items():
        f[f"{k}_per1k"] = len(p.findall(text)) * per1k

    f["conj_per_sent"] = len(CONJ.findall(text)) / n_sent
    f["quote_verb_per_sent"] = len(QUOTE_VERB.findall(text)) / n_sent

    tags = [t.tag for t in tokens]
    n_tok = max(len(tags), 1)
    for name, prefixes in POS_GROUPS.items():
        f[f"pos_{name}"] = sum(tag.startswith(prefixes) for tag in tags) / n_tok

    efs = [t.form for t in tokens if t.tag == "EF"]
    f["ef_per_sent"] = len(efs) / n_sent
    f["ef_type_ratio"] = len(set(efs)) / len(efs) if efs else np.nan

    f["mattr_all"] = mattr([t.form for t in tokens])
    f["mattr_content"] = mattr([t.form for t in tokens if t.tag.startswith(("NN", "VV", "VA", "MAG"))])
    return f


texts_c = dfc["text_ctrl"].tolist()
rows_c = [text_features_ctrl(txt, toks)
          for txt, toks in tqdm(zip(texts_c, kiwi.tokenize(texts_c)), total=len(texts_c))]
featc = pd.DataFrame(rows_c)
featc_df = pd.concat([dfc[["pair_id", "split", "label", "ai_model"]].reset_index(drop=True), featc], axis=1)
featc_df.to_csv("/content/we_features_ctrl.csv", index=False)

FEATURES_C = [c for c in featc.columns if c != "n_chars_nospace"]
print(featc_df.shape, len(FEATURES_C), "features")

# 통제 후에도 남은 길이 교란 확인: 라벨과 글 길이의 상관, 각 피처와 글 길이의 상관
print("라벨-길이 Spearman 상관:", round(featc_df["label"].corr(featc_df["n_chars_nospace"], method="spearman"), 4))
display(featc_df.groupby("label")[FEATURES_C + ["n_chars_nospace"]].mean().T.rename(columns={0: "human(0)", 1: "AI(1)"}).round(4))

# ===== [통제 3] 쌍별 검정 + 분류 (통제된 피처) =====
# 구조: (1) 쌍별 Wilcoxon 검정과 효과크기 dz -> (2) train/validation으로 하이퍼파라미터 선택
#       -> (3) train+validation 재학습 후 test 1회 평가 -> (4) AI 모델별, 길이 구간별 성능 -> (5) 피처 중요도
# 피처 세트: C = 통제 후 전체 25개 / D = C에서 문장부호 밀도 4개(쉼표, 따옴표, 괄호, 가운뎃점) 제외 (민감도 확인용)
from scipy.stats import wilcoxon
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.inspection import permutation_importance

SEED = 20261006

# (1) 쌍별 검정
hc = featc_df[featc_df["label"] == 0].set_index("pair_id")
ac = featc_df[featc_df["label"] == 1].set_index("pair_id").loc[hc.index]
res = []
for col in FEATURES_C:
    d = (ac[col] - hc[col]).dropna()
    if len(d) < 10 or (d == 0).all():
        continue
    res.append({"feature": col, "human_median": hc[col].median(), "ai_median": ac[col].median(),
                "dz": d.mean() / d.std(ddof=1), "ai_higher_rate": (d > 0).mean(), "p": wilcoxon(d)[1]})
overall_c = pd.DataFrame(res)
overall_c["p_bonf"] = (overall_c["p"] * len(overall_c)).clip(upper=1)
overall_c = overall_c.sort_values("dz", key=abs, ascending=False).reset_index(drop=True)
print("[쌍별 검정, 통제 후]")
display(overall_c.round(4))

# (2) 분류: 데이터 분할과 피처 세트
VAL_NAME = [s for s in featc_df["split"].unique() if str(s).startswith("val")][0]
tr = featc_df[featc_df["split"] == "train"].reset_index(drop=True)
va = featc_df[featc_df["split"] == VAL_NAME].reset_index(drop=True)
te = featc_df[featc_df["split"] == "test"].reset_index(drop=True)
FEATURE_SETS_C = {
    "C_ctrl_all": FEATURES_C,
    "D_ctrl_no_punct": [f for f in FEATURES_C if f not in ("comma_per1k", "quote_per1k", "paren_per1k", "middot_per1k")],
}
print("train / val / test rows:", len(tr), len(va), len(te))


def build_model(kind, params):
    if kind == "LogReg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=3000, **params))
    return make_pipeline(SimpleImputer(strategy="median"),
                         HistGradientBoostingClassifier(random_state=SEED, **params))


PARAM_GRID = {
    "LogReg": [{"C": c} for c in (0.01, 0.1, 1, 10)],
    "HGB": [{"learning_rate": lr, "max_leaf_nodes": m, "max_iter": 400}
            for lr in (0.05, 0.1) for m in (15, 31, 63)],
}


def pair_accuracy(frame, prob):
    w = (frame[["pair_id", "label"]].assign(prob=prob)
         .pivot(index="pair_id", columns="label", values="prob").dropna())
    return (w[1] > w[0]).mean()


def evaluate(frame, prob):
    pred = (prob >= 0.5).astype(int)
    return {"accuracy": accuracy_score(frame["label"], pred), "f1": f1_score(frame["label"], pred),
            "auc": roc_auc_score(frame["label"], prob), "pair_acc": pair_accuracy(frame, prob)}


val_rows = []
for set_name, cols in FEATURE_SETS_C.items():
    for kind, grid in PARAM_GRID.items():
        for params in grid:
            m = build_model(kind, params).fit(tr[cols], tr["label"])
            val_rows.append({"feature_set": set_name, "model": kind, "params": params,
                             **evaluate(va, m.predict_proba(va[cols])[:, 1])})
val_res_c = pd.DataFrame(val_rows)
best_c = val_res_c.loc[val_res_c.groupby(["feature_set", "model"])["auc"].idxmax()].reset_index(drop=True)
print("[validation 최고 설정]")
display(best_c.round(4))

# (3) test 평가
trva = pd.concat([tr, va], ignore_index=True)
test_rows, models_c, probs_c = [], {}, {}
for _, r in best_c.iterrows():
    cols = FEATURE_SETS_C[r["feature_set"]]
    m = build_model(r["model"], r["params"]).fit(trva[cols], trva["label"])
    p = m.predict_proba(te[cols])[:, 1]
    models_c[(r["feature_set"], r["model"])], probs_c[(r["feature_set"], r["model"])] = m, p
    test_rows.append({"feature_set": r["feature_set"], "model": r["model"], **evaluate(te, p)})
print("[test 성능, 통제 후]  (참고: 통제 전 B 부스팅 = acc 0.803 / AUC 0.883 / pair 0.941)")
display(pd.DataFrame(test_rows).round(4))

# (4) 세부 분석: C 세트 중 validation AUC가 높은 모델
cb = best_c[best_c["feature_set"] == "C_ctrl_all"].sort_values("auc", ascending=False).iloc[0]
KEY_C = ("C_ctrl_all", cb["model"])
prob = probs_c[KEY_C]
print("세부 분석 모델:", KEY_C)
display(pd.DataFrame(confusion_matrix(te["label"], (prob >= 0.5).astype(int)),
                     index=["actual human(0)", "actual AI(1)"], columns=["pred human", "pred AI"]))

by_gen = []
for g, idx in te.groupby("ai_model").groups.items():
    by_gen.append({"ai_model": g, "n_pairs": len(idx) // 2, **evaluate(te.loc[idx], prob[idx])})
print("[AI 모델별 test 성능]")
display(pd.DataFrame(by_gen).sort_values("auc").reset_index(drop=True).round(3))

te["len_bin"] = pd.qcut(te["n_chars_nospace"], 4)
by_len = []
for b, idx in te.groupby("len_bin", observed=True).groups.items():
    y_sub, p_sub = te.loc[idx, "label"], prob[idx]
    by_len.append({"len_bin": str(b), "n": len(idx), "ai_share": y_sub.mean(),
                   "accuracy": accuracy_score(y_sub, (p_sub >= 0.5).astype(int)),
                   "auc": roc_auc_score(y_sub, p_sub) if y_sub.nunique() == 2 else np.nan})
print("[길이 구간별 test 성능]")
display(pd.DataFrame(by_len).round(3))

# (5) 피처 중요도 (C 세트 부스팅, test AUC 기준 permutation)
cols_c = FEATURE_SETS_C["C_ctrl_all"]
pi = permutation_importance(models_c[("C_ctrl_all", "HGB")], te[cols_c], te["label"], scoring="roc_auc",
                            n_repeats=5, random_state=SEED, n_jobs=-1)
print("[permutation importance 상위 10]")
display(pd.Series(pi.importances_mean, index=cols_c, name="auc_drop").sort_values(ascending=False).head(10).round(4))

# ===== [통제 4] 가장 엄격한 피처 세트 E =====
# 구조: D 세트에서 문장 길이 3개, 숫자 밀도, 숫자 품사 비율을 추가로 뺀 E 세트로
#       (1) validation 튜닝 -> (2) train+validation 재학습 후 test 평가 -> (3) 모델별, 길이별 성능, 중요도
#       텍스트 통제(통제 1)와 피처 추출(통제 2), 평가 함수(통제 3)는 그대로 재사용
DROP_E = ("comma_per1k", "quote_per1k", "paren_per1k", "middot_per1k",
          "sent_len_mean", "sent_len_std", "sent_len_cv", "digit_per1k", "pos_number")
FEATURES_E = [f for f in FEATURES_C if f not in DROP_E]
print(len(FEATURES_E), "features:", FEATURES_E)

# (1) validation 튜닝
val_e = []
for kind, grid in PARAM_GRID.items():
    for params in grid:
        m = build_model(kind, params).fit(tr[FEATURES_E], tr["label"])
        val_e.append({"model": kind, "params": params, **evaluate(va, m.predict_proba(va[FEATURES_E])[:, 1])})
val_e = pd.DataFrame(val_e)
best_e = val_e.loc[val_e.groupby("model")["auc"].idxmax()].reset_index(drop=True)

# (2) test 평가
test_e, models_e, probs_e = [], {}, {}
for _, r in best_e.iterrows():
    m = build_model(r["model"], r["params"]).fit(trva[FEATURES_E], trva["label"])
    p = m.predict_proba(te[FEATURES_E])[:, 1]
    models_e[r["model"]], probs_e[r["model"]] = m, p
    test_e.append({"model": r["model"], **evaluate(te, p)})
test_e = pd.DataFrame(test_e)
display(best_e.round(4)); display(test_e.round(4))

# (3) 세부 분석: validation AUC가 높은 모델 기준
k_e = best_e.sort_values("auc", ascending=False).iloc[0]["model"]
p_e = probs_e[k_e]
cm_e = confusion_matrix(te["label"], (p_e >= 0.5).astype(int))
gen_e = pd.DataFrame([{"ai_model": g, "n_pairs": len(idx) // 2, **evaluate(te.loc[idx], p_e[idx])}
                      for g, idx in te.groupby("ai_model").groups.items()]).sort_values("auc")
len_e = pd.DataFrame([{"len_bin": str(b), "ai_share": te.loc[idx, "label"].mean(),
                       "auc": roc_auc_score(te.loc[idx, "label"], p_e[idx])}
                      for b, idx in te.groupby("len_bin", observed=True).groups.items()])
pi_e = permutation_importance(models_e["HGB"], te[FEATURES_E], te["label"], scoring="roc_auc",
                              n_repeats=5, random_state=SEED, n_jobs=-1)
imp_e = pd.Series(pi_e.importances_mean, index=FEATURES_E).sort_values(ascending=False)
display(gen_e.round(3)); display(len_e.round(3)); display(imp_e.round(4))

