"""Results-section slide figures (SVG, 1600x900). Numbers come from Experiments.md and the team branches.
Usage: python make_results_figures.py
"""
import os
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1600, 900
BLUE, GRAY_BAR, INK, SEC, MUTED, GRID, RULE = "#2a78d6", "#b5b2a8", "#1f1f1e", "#52514e", "#898781", "#e1e0d9", "#1f1f1e"
F = 'font-family="Arial, Helvetica, sans-serif"'


def text(x, y, s, size=26, fill=INK, anchor="start", weight="normal", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" {F} {extra}>{s}</text>'


def hbar(x, y, w, h, fill, r=5):
    r = min(r, w / 2)
    return (f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z" fill="{fill}"/>')


def save(name, body, w=W, h=H):
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>']
    open(os.path.join(HERE, name + ".svg"), "w", encoding="utf-8").write("\n".join(head + body + ["</svg>"]))


# ---------------------------------------------------------------- slide 7: classical methods
# (label lines for the chart, method, member, AUROC val, AUROC test, F1 val, F1 test, note)
DOC = [(["Char n-gram", "+ IG + NB"], "Char n-gram + IG + NB", "Seongmin", 0.684, 0.708, None, None),
       (["Morpheme n-gram", "+ LR"], "Morpheme n-gram + LR", "Seyong", 0.647, 0.647, None, None),
       (["Char n-gram", "BOW + NB"], "Char n-gram BOW + NB", "Seongmin", 0.599, 0.601, None, None),
       (["Word unigram", "+ NB"], "Word unigram + NB", "Seyong", 0.549, 0.537, None, None),
       (["Embeddings", "+ k-NN"], "Embeddings (fastText) + k-NN", "Seyong", 0.528, 0.512, None, None),
       (["Bigram", "perplexity"], "Bigram perplexity", "Seyong", 0.478, 0.432, None, None)]
LINE = [(["Char n-gram", "TF-IDF + LR"], "Char n-gram TF-IDF + LR", "Jaemin", 0.723, 0.730, 0.556, 0.559),
        (["Stylistic", "features + LR"], "Stylistic features + LR", "Minseo", 0.680, 0.722, 0.527, 0.551),
        (["Char n-gram", "+ IG + NB"], "Char n-gram + IG + NB", "Seongmin", 0.716, 0.713, 0.553, 0.551),
        (["Morpheme", "n-gram + LR"], "Morpheme n-gram + LR", "Seyong", 0.706, 0.709, 0.544, 0.543),
        (["n-gram LM", "log-ratio"], "n-gram LM log-ratio", "Minseo", 0.663, 0.654, 0.514, 0.506),
        (["KoGPT2", "perplexity"], "KoGPT2 perplexity", "Minseo", 0.548, 0.587, 0.480, 0.481),
        (["Bigram", "perplexity"], "Bigram perplexity", "Seyong", 0.463, 0.458, 0.478, 0.479)]
VAL_C, TEST_C = "#9ec3ef", BLUE


def classical_table():
    cols = [("Level", 50, "start"), ("Method", 220, "start"), ("Member", 760, "start"),
            ("AUROC val", 1060, "end"), ("AUROC test", 1235, "end"), ("F1 val", 1385, "end"), ("F1 test", 1550, "end")]
    rh, y = 50, 100
    b = [f'<line x1="40" x2="1560" y1="{y - 48}" y2="{y - 48}" stroke="{RULE}" stroke-width="3"/>']
    for name, x, anc in cols:
        b.append(text(x, y - 12, name, 25, INK, anc, "bold"))
    b.append(f'<line x1="40" x2="1560" y1="{y + 6}" y2="{y + 6}" stroke="{RULE}" stroke-width="1.5"/>')
    y += rh
    fmt = lambda v: "—" if v is None else f"{v:.3f}"
    for level, rows in (("Document", DOC), ("Line", LINE)):
        best = max(r[4] if r[4] is not None else -1 for r in rows)
        for i, (_, meth, mem, av, at, fv, ft) in enumerate(rows):
            if i == 0:
                b.append(text(50, y, level, 25, INK, "start", "bold"))
            b.append(text(220, y, meth, 25, INK))
            b.append(text(760, y, mem, 25, SEC))
            b.append(text(1060, y, fmt(av), 25, SEC, "end"))
            b.append(text(1235, y, fmt(at), 25, BLUE if at == best else INK, "end", "bold" if at == best else "normal"))
            b.append(text(1385, y, fmt(fv), 25, SEC, "end"))
            b.append(text(1550, y, fmt(ft), 25, INK, "end"))
            y += rh
        if level == "Document":
            b.append(f'<line x1="40" x2="1560" y1="{y - rh + 18}" y2="{y - rh + 18}" stroke="{GRID}" stroke-width="1.5"/>')
            y += 8
    b.append(f'<line x1="40" x2="1560" y1="{y - rh + 18}" y2="{y - rh + 18}" stroke="{RULE}" stroke-width="3"/>')
    save("classical_table", b, h=y + 10)


def classical_chart(name, title, rows):
    """Wide grouped bar chart: validation (light) and test (dark) AUROC per method."""
    Wc, Hc = 1600, 405
    L, R, T, B, lo, hi = 110, 1570, 70, 330, 0.4, 0.8
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = [text(L, 40, title, 30, INK, "start", "bold")]
    lx = R - 330
    for c, t in ((VAL_C, "validation"), (TEST_C, "test")):
        b.append(f'<rect x="{lx}" y="20" width="22" height="22" rx="4" fill="{c}"/>'); b.append(text(lx + 30, 39, t, 22, SEC)); lx += 170
    for t in (0.4, 0.5, 0.6, 0.7, 0.8):
        b.append(f'<line x1="{L}" x2="{R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="{GRID}" stroke-width="1.5"/>')
        b.append(text(L - 14, Y(t) + 8, f"{t:.1f}", 21, MUTED, "end"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{Y(0.5):.1f}" y2="{Y(0.5):.1f}" stroke="{SEC}" stroke-width="2" stroke-dasharray="7 6"/>')
    b.append(text(R, Y(0.5) - 8, "random", 19, SEC, "end"))
    b.append(text(40, (T + B) / 2, "AUROC", 22, SEC, "middle", extra=f'transform="rotate(-90 40 {(T + B) / 2:.1f})"'))
    gw = (R - L) / len(rows); bw = min(70, gw * 0.3)
    for i, (lines, _, _, av, at, _, _) in enumerate(rows):
        cx = L + gw * (i + 0.5)
        for v, c, dx in ((av, VAL_C, -bw - 3), (at, TEST_C, 3)):
            x = cx + dx
            if v is None:
                b.append(text(x + bw / 2, B - 10, "n/a", 18, MUTED, "middle"))
                continue
            top = Y(max(v, lo))
            b.append(f'<path d="M{x:.1f},{B} V{top + 4:.1f} Q{x:.1f},{top:.1f} {x + 4:.1f},{top:.1f} H{x + bw - 4:.1f} Q{x + bw:.1f},{top:.1f} {x + bw:.1f},{top + 4:.1f} V{B} Z" fill="{c}"/>')
            b.append(text(x + bw / 2, top - 8, f"{v:.3f}", 19, INK, "middle", "bold" if c == TEST_C else "normal"))
        for j, ln in enumerate(lines):
            b.append(text(cx, B + 34 + j * 26, ln, 21, INK, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save(name, b, w=Wc, h=Hc)


def classical_bars():
    classical_chart("classical_doc_bars", "Step 1: Document-level", DOC)
    classical_chart("classical_line_bars", "Step 2: Line-level", LINE)


# ---------------------------------------------------------------- slide 8: step 3 (encoder) and step 4 (context)
# (label lines, test AI-line F1, lines visible on each side of the target; 99 = whole article).
# Final Kaggle runs (runs_final/results/summary.md); whole article = mean of 3 seeds (0.861 ± 0.005)
CTX = [(["Best classical", "(TF-IDF + LR)"], 0.559, 0),
       (["Target line", "only"], 0.682, 0),
       (["± 1 line"], 0.794, 1),
       (["± 2 lines"], 0.824, 2),
       (["Whole", "article"], 0.861, 99)]
CTX_LIGHT, EDGE, MODEL_C = "#9ec3ef", "#c9c7bf", "#2a8c82"


def encoder_context_bars():
    Wc, Hc = 1600, 600
    L, R, T, B, lo, hi = 110, 1570, 140, 470, 0.5, 0.9
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    lx = R - 400  # legend for the input diagrams
    b.append(f'<rect x="{lx}" y="22" width="22" height="22" rx="3" fill="{BLUE}"/>'); b.append(text(lx + 32, 41, "target line", 22, SEC))
    lx += 190
    b.append(f'<rect x="{lx}" y="22" width="22" height="22" rx="3" fill="{CTX_LIGHT}"/>'); b.append(text(lx + 32, 41, "model input", 22, SEC))
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        b.append(f'<line x1="{L}" x2="{R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="{GRID}" stroke-width="1.5"/>')
        b.append(text(L - 14, Y(t) + 8, f"{t:.1f}", 21, MUTED, "end"))
    b.append(text(40, (T + B) / 2, "AI-line F1 (test)", 22, SEC, "middle", extra=f'transform="rotate(-90 40 {(T + B) / 2:.1f})"'))
    gw = (R - L) / len(CTX); bw = 130
    cx = [L + gw * (i + 0.5) for i in range(len(CTX))]
    for i, (lines, v, k) in enumerate(CTX):
        x, top = cx[i] - bw / 2, Y(v)
        b.append(f'<path d="M{x:.1f},{B} V{top + 5:.1f} Q{x:.1f},{top:.1f} {x + 5:.1f},{top:.1f} H{x + bw - 5:.1f} '
                 f'Q{x + bw:.1f},{top:.1f} {x + bw:.1f},{top + 5:.1f} V{B} Z" fill="{GRAY_BAR if i == 0 else MODEL_C}"/>')
        b.append(text(cx[i], top - 12, f"{v:.3f}", 24, INK, "middle", "bold"))
        n, sq, gap = 9, 16, 4  # nine-line article, target in the middle
        x0 = cx[i] - (n * (sq + gap) - gap) / 2
        for j in range(n):
            d = abs(j - n // 2)
            fill, st = (BLUE, "") if d == 0 else ((CTX_LIGHT, "") if d <= k else ("#ffffff", f' stroke="{EDGE}" stroke-width="1.5"'))
            b.append(f'<rect x="{x0 + j * (sq + gap):.1f}" y="{B + 24}" width="{sq}" height="{sq}" rx="3" fill="{fill}"{st}/>')
        for j, ln in enumerate(lines):
            b.append(text(cx[i], B + 82 + j * 28, ln, 23, INK, "middle"))
    for a, z, label, gain in ((0, 1, "Step 3: pretrained encoder", CTX[1][1] - CTX[0][1]),
                              (2, 4, "Step 4: wider context", CTX[4][1] - CTX[1][1])):
        y = Y(max(r[1] for r in CTX[a:z + 1])) - 62
        b.append(f'<path d="M{cx[a]:.1f},{y + 14:.1f} V{y:.1f} H{cx[z]:.1f} V{y + 14:.1f}" fill="none" stroke="{SEC}" stroke-width="2"/>')
        b.append(text((cx[a] + cx[z]) / 2, y - 14, f'<tspan font-weight="bold">{label}</tspan><tspan dx="22" font-weight="bold">+{gain:.3f}</tspan>', 24, INK, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("encoder_context_bars", b, w=Wc, h=Hc)


# ---------------------------------------------------------------- slide 9: problem analysis and step 5 (layout test)
HMM_LIGHT, AI_C = "#d5ebe8", BLUE


def vbar(x, top, bw, base, fill, stroke=None):
    st = f' stroke="{stroke}" stroke-width="2"' if stroke else ""
    return (f'<path d="M{x:.1f},{base} V{top + 5:.1f} Q{x:.1f},{top:.1f} {x + 5:.1f},{top:.1f} H{x + bw - 5:.1f} '
            f'Q{x + bw:.1f},{top:.1f} {x + bw:.1f},{top + 5:.1f} V{base} Z" fill="{fill}"{st}/>')


def axes(b, L, R, T, B, ticks, Y, label):
    for t in ticks:
        b.append(f'<line x1="{L}" x2="{R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="{GRID}" stroke-width="1.5"/>')
        b.append(text(L - 14, Y(t) + 8, f"{t:.1f}", 21, MUTED, "end"))
    b.append(text(34, (T + B) / 2, label, 22, SEC, "middle", extra=f'transform="rotate(-90 34 {(T + B) / 2:.1f})"'))


# (label lines, test AI-line F1, outlined = HMM). Final Kaggle runs; whole article = mean of 3 seeds
HINT = [(["Target line", "only"], 0.682, False), (["Target line", "+ HMM"], 0.831, True),
        (["± 1 line"], 0.794, False), (["± 2 lines"], 0.824, False), (["Whole", "article"], 0.861, False)]


def hmm_hint_bars():
    """No context + a 'AI lines come in a row' rule (HMM) is as good as reading neighbouring lines."""
    Wc, Hc = 1000, 560
    L, R, T, B, lo, hi = 100, 980, 70, 430, 0.5, 0.9
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    axes(b, L, R, T, B, (0.5, 0.6, 0.7, 0.8, 0.9), Y, "AI-line F1 (test)")
    gw = (R - L) / len(HINT); bw = 104
    for i, (lines, v, hm) in enumerate(HINT):
        cx = L + gw * (i + 0.5)
        b.append(vbar(cx - bw / 2, Y(v), bw, B, HMM_LIGHT if hm else MODEL_C, MODEL_C if hm else None))
        b.append(text(cx, Y(v) - 12, f"{v:.3f}", 24, INK, "middle", "bold"))
        for j, ln in enumerate(lines):
            b.append(text(cx, B + 38 + j * 28, ln, 22, INK, "middle"))
    b.append(f'<line x1="{L + gw * 2:.1f}" x2="{L + gw * 2:.1f}" y1="{T - 20}" y2="{B + 90}" stroke="{EDGE}" stroke-width="1.5"/>')
    b.append(text(L + gw, 40, "no context", 22, SEC, "middle"))
    b.append(text(L + gw * 3.5, 40, "with context", 22, SEC, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("hmm_hint_bars", b, w=Wc, h=Hc)


# (label lines, contiguous F1, scattered F1, drop). Final T2 test set (228 articles, each in both layouts),
# metrics.json T2_test f1_by_kind contig3 / scatter3 (4 decimals); whole article = mean of 3 seeds
# (contig3 0.6023 0.5775 0.5949, scatter3 0.3480 0.3466 0.3263). Drop from the 4-decimal values, shown rounded half up.
LAYOUT = [(["Target line", "only"], 0.6169, 0.6094, "0.0075"), (["± 1 line"], 0.6446, 0.3612, "0.2834"),
          (["± 2 lines"], 0.5857, 0.2993, "0.2864"), (["Whole", "article"], 0.5916, 0.3403, "0.2513"),
          (["Target line", "+ HMM"], 0.6146, 0.3436, "0.2710")]
SCAT_C = "#a9d6cf"


def layout_row(b, x0, y, ai, sq=18, gap=5):
    for j in range(9):
        on = j in ai
        b.append(f'<rect x="{x0 + j * (sq + gap):.1f}" y="{y}" width="{sq}" height="{sq}" rx="3" fill="{AI_C if on else "#ffffff"}"'
                 + ("" if on else f' stroke="{EDGE}" stroke-width="1.5"') + "/>")


def layout_test_bars():
    Wc, Hc = 1600, 545
    L, R, T, B, lo, hi = 100, 1570, 110, 440, 0.2, 0.8
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    # legend: bar colour + the layout it stands for (blue = AI-rewritten line)
    lx = L + 10
    for c, name, ai in ((MODEL_C, "contiguous", (3, 4, 5)), (SCAT_C, "scattered", (1, 4, 7))):
        b.append(f'<rect x="{lx}" y="30" width="24" height="24" rx="4" fill="{c}"/>')
        b.append(text(lx + 34, 50, name, 23, INK))
        layout_row(b, lx + 165, 33, ai)
        lx += 560
    b.append(f'<rect x="{R - 225}" y="33" width="18" height="18" rx="3" fill="{AI_C}"/>')
    b.append(text(R - 198, 50, "AI-rewritten line", 21, SEC))
    axes(b, L, R, T, B, (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8), Y, "AI-line F1")
    gw = (R - L) / len(LAYOUT); bw = 96
    for i, (lines, c3, s3, drop) in enumerate(LAYOUT):
        cx = L + gw * (i + 0.5)
        for v, c, dx in ((c3, MODEL_C, -bw - 4), (s3, SCAT_C, 4)):
            b.append(vbar(cx + dx, Y(v), bw, B, c))
            b.append(text(cx + dx + bw / 2, Y(v) - 10, str(Decimal(str(v)).quantize(Decimal("0.001"), ROUND_HALF_UP)), 21, INK, "middle"))
        b.append(text(cx, Y(max(c3, s3)) - 50, "−" + str(Decimal(drop).quantize(Decimal("0.001"), ROUND_HALF_UP)), 26, INK, "middle", "bold"))
        for j, ln in enumerate(lines):
            b.append(text(cx, B + 38 + j * 28, ln, 22, INK, "middle"))
    b.append(f'<line x1="{L + gw * 4:.1f}" x2="{L + gw * 4:.1f}" y1="{T - 10}" y2="{B + 90}" stroke="{EDGE}" stroke-width="1.5" stroke-dasharray="6 6"/>')
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("layout_test_bars", b, w=Wc, h=Hc)


# ---------------------------------------------------------------- slide 10: LLM + LoRA vs encoders
# (label lines, test AI-line F1 target line only, whole article). KoELECTRA/Kanana: Minseo round 3 (all_results.md);
# KLUE-RoBERTa: overnight runs (to be replaced by the final notebook's numbers).
LLM = [(["KoELECTRA-small", "14M"], 0.662, 0.810),
       (["KLUE-RoBERTa-base", "≈110M"], 0.683, 0.863),
       (["Kanana-2 + LoRA", "1.3B (19M trained)"], 0.669, 0.800)]


def llm_bars():
    Wc, Hc = 1600, 560
    L, R, T, B, lo, hi = 100, 1570, 100, 430, 0.5, 0.9
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    lx = R - 470
    for c, t in ((SCAT_C, "target line only"), (MODEL_C, "whole article")):
        b.append(f'<rect x="{lx}" y="30" width="24" height="24" rx="4" fill="{c}"/>'); b.append(text(lx + 34, 50, t, 23, INK)); lx += 250
    axes(b, L, R, T, B, (0.5, 0.6, 0.7, 0.8, 0.9), Y, "AI-line F1 (test)")
    gw = (R - L) / len(LLM); bw = 150
    for i, (lines, v1, v2) in enumerate(LLM):
        cx = L + gw * (i + 0.5)
        for v, c, dx in ((v1, SCAT_C, -bw - 6), (v2, MODEL_C, 6)):
            b.append(vbar(cx + dx, Y(v), bw, B, c))
            b.append(text(cx + dx + bw / 2, Y(v) - 12, f"{v:.3f}", 26, INK, "middle", "bold"))
        b.append(text(cx, B + 40, lines[0], 25, INK, "middle", "bold"))
        b.append(text(cx, B + 72, lines[1], 22, SEC, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("llm_lora_bars", b, w=Wc, h=Hc)


# ---------------------------------------------------------------- language analysis (experiment E, train split)
# final_analysis.py language: human articles vs full rewrites (same line positions); log-odds z-scores
# (Monroe et al. 2008, min count 30) and line-start rates per 1,000 lines
FKO = 'font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif"'
HUMAN_C = "#8a877e"
WORDS_AI = [("뒤", "after", 14.3), ("여러", "several", 12.3), ("가운데", "amid", 10.6), ("역시", "also", 8.6),
            ("데", "in doing", 8.1), ("같은", "such as", 8.0), ("새로", "newly", 7.9), ("이", "this", 7.6)]
WORDS_HU = [("대한", "about", 14.4), ("통해", "through", 13.1), ("있는", "being", 11.7), ("말했다", "said", 11.4),
            ("또", "also", 11.1), ("및", "and", 10.1), ("경우", "case", 9.3), ("관계자는", "an official", 8.7)]


def lang_words():
    Wc, Hc = 1600, 600
    cx, top, rh, scale = 800, 110, 56, 520 / 16
    b = [text(cx - 30, 50, "more frequent in human lines", 26, HUMAN_C, "end", "bold"),
         text(cx + 30, 50, "more frequent in AI lines", 26, AI_C, "start", "bold")]
    for i, ((wa, ga, za), (wh, gh, zh)) in enumerate(zip(WORDS_AI, WORDS_HU)):
        y = top + i * rh
        b.append(hbar(cx + 4, y, za * scale, 38, AI_C))
        b.append(f'<path d="M{cx - 4:.1f},{y} H{cx - 4 - zh * scale + 5:.1f} Q{cx - 4 - zh * scale:.1f},{y} {cx - 4 - zh * scale:.1f},{y + 5} '
                 f'V{y + 33} Q{cx - 4 - zh * scale:.1f},{y + 38} {cx - 4 - zh * scale + 5:.1f},{y + 38} H{cx - 4:.1f} Z" fill="{HUMAN_C}"/>')
        b.append(f'<text x="{cx + 14 + za * scale:.1f}" y="{y + 28}" font-size="26" fill="{INK}" {FKO}><tspan font-weight="bold">{wa}</tspan>'
                 f'<tspan font-size="20" fill="{SEC}"> {ga}</tspan></text>')
        b.append(f'<text x="{cx - 14 - zh * scale:.1f}" y="{y + 28}" font-size="26" fill="{INK}" text-anchor="end" {FKO}>'
                 f'<tspan font-size="20" fill="{SEC}">{gh} </tspan><tspan font-weight="bold">{wh}</tspan></text>')
    b.append(f'<line x1="{cx}" x2="{cx}" y1="{top - 14}" y2="{top + 8 * rh - 6}" stroke="{MUTED}" stroke-width="2"/>')
    b.append(text(cx, top + 8 * rh + 30, "log-odds z-score, human articles vs full AI rewrites (train split)", 20, MUTED, "middle"))
    save("lang_words", b, w=Wc, h=Hc)


# line-start rate per 1,000 lines: (group, colour, 아울러, 특히)
CONN = [("Human", HUMAN_C, 3.5, 15.6), ("GPT Sol", "#10a37f", 2.3, 3.5), ("GPT Luna", "#10a37f", 3.7, 3.0),
        ("GPT Astra", "#10a37f", 3.1, 5.5), ("Claude Sonnet", "#d97757", 2.6, 3.0), ("Claude Opus", "#d97757", 9.6, 3.7),
        ("Gemini Argon", "#4285f4", 43.3, 15.6)]


def lang_connectives():
    Wc, Hc = 800, 520
    b = []
    for p, (word, gloss, col, hi) in enumerate((("아울러", "additionally", 2, 48),)):   # 특히 panel dropped for the slides
        L, R, T, B = 110 + p * 790, 760 + p * 790, 90, 400
        Y = lambda v: B - v / hi * (B - T)
        b.append(f'<text x="{L}" y="45" font-size="30" fill="{INK}" font-weight="bold" {FKO}>“{word}…”'
                 f'<tspan font-size="22" font-weight="normal" fill="{SEC}"> {gloss}</tspan></text>')
        for t in range(0, hi + 1, hi // 4):
            b.append(f'<line x1="{L}" x2="{R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="{GRID}" stroke-width="1.5"/>')
            b.append(text(L - 12, Y(t) + 7, str(t), 19, MUTED, "end"))
        gw = (R - L) / len(CONN); bw = gw * 0.62
        for i, row in enumerate(CONN):
            v, cx = row[col], L + gw * (i + 0.5)
            b.append(vbar(cx - bw / 2, Y(v), bw, B, row[1]))
            b.append(text(cx, Y(v) - 9, f"{v:.1f}", 19, INK, "middle", "bold"))
            for j, part in enumerate(row[0].split(" ")):
                b.append(text(cx, B + 28 + j * 23, part, 18, INK, "middle"))
        b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    b.append(text(34, 245, "lines starting with the word, per 1,000", 19, SEC, "middle", extra='transform="rotate(-90 34 245)"'))
    save("lang_connectives", b, w=Wc, h=Hc)


# ---------------------------------------------------------------- final runs (experiments/jaemin/runs_final, Kaggle)
# results/summary.md and holdout.md; test AI-line F1, thresholds from validation


def bars_with_values(b, cx, bw, gap, vals, colours, Y, B, size=21):
    n = len(vals); x0 = cx - (n * bw + (n - 1) * gap) / 2
    for j, (v, c) in enumerate(zip(vals, colours)):
        x = x0 + j * (bw + gap)
        b.append(vbar(x, Y(v), bw, B, c))
        b.append(text(x + bw / 2, Y(v) - 10, f"{v:.3f}", size, INK, "middle"))


def legend(b, x, y, items, step):
    for c, t in items:
        b.append(f'<rect x="{x}" y="{y}" width="24" height="24" rx="4" fill="{c}"/>'); b.append(text(x + 34, y + 20, t, 23, INK)); x += step


# context direction: (label lines, F1, lines before, lines after)
PREV = [(["Target line", "only"], 0.682, 0, 0), (["2 preceding lines", "(GPT-Killer style)"], 0.763, 2, 0),
        (["± 1 line"], 0.794, 1, 1), (["± 2 lines"], 0.824, 2, 2)]


def context_direction_bars():
    Wc, Hc = 1400, 560
    L, R, T, B, lo, hi = 100, 1370, 70, 400, 0.5, 0.9
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    axes(b, L, R, T, B, (0.5, 0.6, 0.7, 0.8, 0.9), Y, "AI-line F1 (test)")
    gw = (R - L) / len(PREV); bw = 130
    for i, (lines, v, before, after) in enumerate(PREV):
        cx = L + gw * (i + 0.5)
        b.append(vbar(cx - bw / 2, Y(v), bw, B, MODEL_C))
        b.append(text(cx, Y(v) - 12, f"{v:.3f}", 24, INK, "middle", "bold"))
        n, sq, gap = 9, 16, 4
        x0 = cx - (n * (sq + gap) - gap) / 2
        for j in range(n):
            d = j - n // 2
            fill, st = (BLUE, "") if d == 0 else ((CTX_LIGHT, "") if -before <= d <= after else ("#ffffff", f' stroke="{EDGE}" stroke-width="1.5"'))
            b.append(f'<rect x="{x0 + j * (sq + gap):.1f}" y="{B + 24}" width="{sq}" height="{sq}" rx="3" fill="{fill}"{st}/>')
        for j, ln in enumerate(lines):
            b.append(text(cx, B + 82 + j * 28, ln, 23, INK, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("context_direction_bars", b, w=Wc, h=Hc)


# training data: (name, T1 F1, middle F1, T2 contig3, T2 scatter3); D0 = 3 seeds, D2 = 2 seeds (means)
AUG = [("D0  original train (7,000)", 0.861, 0.637, 0.592, 0.340),
       ("D1  + 2,246 augmented", 0.860, 0.663, 0.640, 0.471),
       ("D2  + 6,629 augmented", 0.825, 0.674, 0.669, 0.537)]
AUG_C = ["#cfe8e4", "#7fc0b6", MODEL_C]


def augment_bars():
    Wc, Hc = 1600, 580
    L, R, T, B, lo, hi = 100, 1570, 110, 450, 0.2, 0.9
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    legend(b, L + 10, 30, [(c, a[0]) for c, a in zip(AUG_C, AUG)], 480)
    axes(b, L, R, T, B, (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), Y, "AI-line F1 (test)")
    groups = [(["Original test (T1)"], 1), (["T1: middle-inserted", "articles only"], 2),
              (["Layout test:", "3 contiguous lines"], 3), (["Layout test:", "3 scattered lines"], 4)]
    gw = (R - L) / len(groups); bw = 92
    for i, (lines, k) in enumerate(groups):
        cx = L + gw * (i + 0.5)
        bars_with_values(b, cx, bw, 10, [a[k] for a in AUG], AUG_C, Y, B)
        for j, ln in enumerate(lines):
            b.append(text(cx, B + 38 + j * 28, ln, 22, INK, "middle"))
    cx = L + gw * 3.5; y = Y(0.609)   # target-line-only model on the scattered layout, for reference
    b.append(f'<line x1="{cx - 175:.1f}" x2="{cx + 175:.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{SEC}" stroke-width="2" stroke-dasharray="7 6"/>')
    b.append(text(cx, y - 12, "target line only: 0.609", 20, SEC, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("augment_bars", b, w=Wc, h=Hc)


# (provider, F1 with the provider in training, F1 with it held out, drop from unrounded F1); test articles of that provider
HOLD = [("GPT (OpenAI)", 0.875, 0.688, 0.186), ("Claude (Anthropic)", 0.876, 0.803, 0.073), ("Gemini (Google)", 0.880, 0.720, 0.160)]


def holdout_bars():
    Wc, Hc = 1400, 560
    L, R, T, B, lo, hi = 100, 1370, 120, 450, 0.5, 0.95
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    legend(b, L + 10, 30, [(MODEL_C, "provider seen in training"), (SCAT_C, "provider held out from training")], 420)
    axes(b, L, R, T, B, (0.5, 0.6, 0.7, 0.8, 0.9), Y, "AI-line F1 (test)")
    gw = (R - L) / len(HOLD); bw = 130
    for i, (name, seen, unseen, drop) in enumerate(HOLD):
        cx = L + gw * (i + 0.5)
        bars_with_values(b, cx, bw, 12, [seen, unseen], [MODEL_C, SCAT_C], Y, B, 24)
        b.append(text(cx, Y(seen) - 52, f"−{drop:.3f}", 26, INK, "middle", "bold"))
        b.append(text(cx, B + 40, name, 24, INK, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("holdout_bars", b, w=Wc, h=Hc)


# step summary: (label lines, test F1, grey = classical baseline). runs_final README:
# whole article = base, 3 seeds; new head = KLUE-RoBERTa-large with the ctx head (D1, 2 seeds, mean);
# final = validation-selected ensemble (large ctx x2, base ctx, large linear) + HMM, chosen on validation.
STAIRS = [(["Best classical", "TF-IDF + LR"], 0.559, True), (["Encoder", "target line only"], 0.682, False),
          (["Encoder", "whole article"], 0.861, False), (["Large + new head", "contrast + BiLSTM"], 0.887, False),
          (["Final", "ensemble + HMM"], 0.910, False)]


def final_steps_bars():
    Wc, Hc = 1600, 560
    L, R, T, B, lo, hi = 100, 1570, 80, 430, 0.5, 0.95
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    axes(b, L, R, T, B, (0.5, 0.6, 0.7, 0.8, 0.9), Y, "AI-line F1 (test)")
    gw = (R - L) / len(STAIRS); bw = 140
    for i, (lines, v, grey) in enumerate(STAIRS):
        cx = L + gw * (i + 0.5)
        b.append(vbar(cx - bw / 2, Y(v), bw, B, GRAY_BAR if grey else MODEL_C))
        b.append(text(cx, Y(v) - 12, f"{v:.3f}", 26, INK, "middle", "bold"))
        if i:
            b.append(text(cx, Y(v) - 46, f"+{v - STAIRS[i - 1][1]:.3f}", 22, SEC, "middle"))
        b.append(text(cx, B + 40, lines[0], 24, INK, "middle", "bold"))
        b.append(text(cx, B + 70, lines[1], 22, SEC, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("final_steps_bars", b, w=Wc, h=Hc)


# experiment K (runs_final/results/editdist.md): recall of AI lines by character similarity to the original line,
# 6-model ensemble, test. (bin label, recall full rewrites, recall middle-inserted, share of middle AI lines in bin)
SIM = [("&lt; 0.50", 0.945, 0.747, 10), ("0.50–0.70", 0.967, 0.746, 23), ("0.70–0.85", 0.955, 0.716, 43),
       ("0.85–0.95", 0.935, 0.596, 19), ("≥ 0.95", 0.886, 0.541, 4)]


def similarity_bars():
    Wc, Hc = 1600, 580
    L, R, T, B, lo, hi = 100, 1570, 100, 430, 0.4, 1.0
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    legend(b, L + 10, 30, [(MODEL_C, "fully rewritten articles"), (SCAT_C, "AI lines inserted in the middle")], 420)
    axes(b, L, R, T, B, (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0), Y, "recall of AI lines (test)")
    gw = (R - L) / len(SIM); bw = 120
    for i, (lab, full, mid, share) in enumerate(SIM):
        cx = L + gw * (i + 0.5)
        bars_with_values(b, cx, bw, 10, [full, mid], [MODEL_C, SCAT_C], Y, B, 22)
        b.append(text(cx, B + 38, lab, 23, INK, "middle", "bold"))
        b.append(text(cx, B + 68, f"{share}% of middle AI lines", 20, SEC, "middle"))
    b.append(text((L + R) / 2, B + 112, "character similarity between the AI line and the original line it replaced", 22, SEC, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("similarity_bars", b, w=Wc, h=Hc + 20)


# experiment J (runs_final/results/features.md): feature groups added greedily by validation AUROC; test F1
FSEL = [("Article", "context", 0.518), ("+ Position", "", 0.535), ("+ Marker", "words", 0.547), ("+ Length", "", 0.552),
        ("+ Sentence", "ending", 0.555), ("+ Connective", "", 0.557), ("+ Punctuation", "", 0.559)]


def feature_selection_bars():
    Wc, Hc = 1600, 560
    L, R, T, B, lo, hi = 100, 1570, 60, 430, 0.5, 0.9
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    axes(b, L, R, T, B, (0.5, 0.6, 0.7, 0.8, 0.9), Y, "AI-line F1 (test)")
    for v, lab in ((0.861, "encoder, whole article 0.861"), (0.682, "encoder, target line only 0.682")):
        b.append(f'<line x1="{L}" x2="{R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{MODEL_C}" stroke-width="2.5" stroke-dasharray="9 7"/>')
        b.append(text(R - 6, Y(v) + 30, lab, 22, MODEL_C, "end", "bold"))
    gw = (R - L) / len(FSEL); bw = 120
    for i, (l1, l2, v) in enumerate(FSEL):
        cx = L + gw * (i + 0.5)
        b.append(vbar(cx - bw / 2, Y(v), bw, B, GRAY_BAR))
        b.append(text(cx, Y(v) - 12, f"{v:.3f}", 22, INK, "middle", "bold"))
        b.append(text(cx, B + 38, l1, 22, INK, "middle"))
        if l2:
            b.append(text(cx, B + 66, l2, 22, INK, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("feature_selection_bars", b, w=Wc, h=Hc)


# slide 12 right column: findings of the language analysis, one plain black text block per image
FINDINGS = [("lang_finding_human", "Human: who said it", [("말했다", "said"), ("관계자는", "an official"), ("통해", "through")],
             ["→ facts are attributed to a source"]),
            ("lang_finding_ai", "AI: how it happened", [("뒤", "after"), ("가운데", "amid"), ("여러", "several")],
             ["→ events are linked into one smooth story,", "    details made general"]),
            ("lang_finding_llm", "Each LLM: its own habit", None,
             ["Gemini starts lines with <tspan font-weight=\"bold\">아울러</tspan>", "12× more often than humans"])]


def lang_findings():
    Wc = 720
    for name, head, words, lines in FINDINGS:
        b = [f'<text x="10" y="44" font-size="34" font-weight="bold" fill="{INK}" {FKO}>{head}</text>']
        y = 44
        if words:
            y += 54
            parts = "".join(f'<tspan font-weight="bold">{k}</tspan><tspan font-size="24"> {e}</tspan>' + ("<tspan>    </tspan>" if i < len(words) - 1 else "")
                            for i, (k, e) in enumerate(words))
            b.append(f'<text x="10" y="{y}" font-size="32" fill="{INK}" xml:space="preserve" {FKO}>{parts}</text>')
        for ln in lines:
            y += 44
            b.append(f'<text x="10" y="{y}" font-size="28" fill="{INK}" xml:space="preserve" {FKO}>{ln}</text>')
        save(name, b, w=Wc, h=y + 20)


# slide 12 table: occurrences per 1,000 lines, train split, human articles (21,513 lines) vs full AI rewrites
# (20,575 changed lines). Counted with regexes: 관계자 / 따르면 / 여러 / 가운데 substring; 뒤 as a separate word;
# said-type ending = line ends with 말했다|밝혔다|전했다|설명했다|강조했다|덧붙였다; digit = any 0-9.
# (group, word, meaning, human, AI)
RATES = [("Source", "관계자", "an official", 27.9, 15.7), ("Source", "따르면", "according to", 24.1, 15.1),
         ("Source", "…말했다 / 밝혔다", "…said / stated", 109.1, 76.3),
         ("Retelling", "여러", "several", 4.6, 18.1), ("Retelling", "뒤", "after", 8.3, 28.2),
         ("Retelling", "가운데", "amid", 12.8, 28.5),
         ("Facts", "numbers", "line has a digit", 510.5, 509.4)]


def lang_rate_table():
    cols = [("", 20, "start"), ("Word", 190, "start"), ("Human", 720, "end"), ("AI", 870, "end"), ("Ratio", 1060, "end")]
    rh, y, Wt = 58, 70, 1080
    b = [f'<line x1="10" x2="{Wt}" y1="{y - 46}" y2="{y - 46}" stroke="{RULE}" stroke-width="3"/>']
    for name, x, anc in cols:
        b.append(f'<text x="{x}" y="{y - 10}" font-size="28" font-weight="bold" fill="{INK}" text-anchor="{anc}" {FKO}>{name}</text>')
    b.append(f'<line x1="10" x2="{Wt}" y1="{y + 6}" y2="{y + 6}" stroke="{RULE}" stroke-width="1.5"/>')
    y += rh
    prev = None
    for g, w, mean, h, a in RATES:
        if prev and g != prev:
            b.append(f'<line x1="10" x2="{Wt}" y1="{y - rh + 20}" y2="{y - rh + 20}" stroke="{GRID}" stroke-width="1.5"/>')
            y += 8
        if g != prev:
            b.append(f'<text x="20" y="{y}" font-size="28" font-weight="bold" fill="{INK}" {FKO}>{g}</text>')
        hi, lo = max(h, a), min(h, a)
        ratio = "same" if hi / lo < 1.05 else f'{"human" if h > a else "AI"} {hi / lo:.1f}×'
        b.append(f'<text x="190" y="{y}" font-size="28" fill="{INK}" {FKO}><tspan font-weight="bold">{w}</tspan>'
                 f'<tspan font-size="22" fill="{SEC}">  {mean}</tspan></text>')
        for x, v, big in ((720, h, h > a * 1.05), (870, a, a > h * 1.05)):
            b.append(f'<text x="{x}" y="{y}" font-size="28" fill="{INK}" text-anchor="end" font-weight="{"bold" if big else "normal"}" {FKO}>{v:.1f}</text>')
        b.append(f'<text x="1060" y="{y}" font-size="28" fill="{INK}" text-anchor="end" font-weight="bold" {FKO}>{ratio}</text>')
        prev = g; y += rh
    b.append(f'<line x1="10" x2="{Wt}" y1="{y - rh + 20}" y2="{y - rh + 20}" stroke="{RULE}" stroke-width="3"/>')
    b.append(f'<text x="10" y="{y + 16}" font-size="21" fill="{MUTED}" {FKO}>per 1,000 lines; human articles vs full AI rewrites (train split)</text>')
    save("lang_rate_table", b, w=Wt + 20, h=y + 34)


# slide 13: all hand-made clues in one logistic regression (experiment J, test F1 0.559) vs the encoders.
# (label lines, F1, grey = hand-made features, list of what the model sees)
CLUES = [(["Hand-made clues", "+ logistic regression"], 0.559, True,
          ["marker words", "sentence endings", "connectives", "length, punctuation", "position", "article word balance"]),
         (["Encoder", "target line only"], 0.682, False, ["the line's text"]),
         (["Encoder", "whole article"], 0.861, False, ["the whole article's text"])]


def clues_vs_encoder_bars():
    Wc, Hc = 1400, 640
    L, R, T, B, lo, hi = 100, 1370, 60, 400, 0.4, 0.9
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    axes(b, L, R, T, B, (0.4, 0.5, 0.6, 0.7, 0.8, 0.9), Y, "AI-line F1 (test)")
    gw = (R - L) / len(CLUES); bw = 170
    for i, (lines, v, grey, sees) in enumerate(CLUES):
        cx = L + gw * (i + 0.5)
        b.append(vbar(cx - bw / 2, Y(v), bw, B, GRAY_BAR if grey else MODEL_C))
        b.append(text(cx, Y(v) - 12, f"{v:.3f}", 28, INK, "middle", "bold"))
        b.append(text(cx, B + 40, lines[0], 25, INK, "middle", "bold"))
        b.append(text(cx, B + 70, lines[1], 22, SEC, "middle"))
        b.append(text(cx, B + 112, "sees: " + sees[0] if len(sees) == 1 else "sees:", 20, MUTED, "middle"))
        if len(sees) > 1:
            for j, s in enumerate(sees):
                b.append(text(cx, B + 138 + j * 22, s, 19, MUTED, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("clues_vs_encoder_bars", b, w=Wc, h=Hc + 60)


# slide 13: input-removal test on the KLUE-RoBERTa-large article model (D1, seed 1), test, validation threshold.
# runs_final/results/large/perturb_s1.md. (label lines, share of test lines changed, F1, middle F1)
PERTURB = [(["Original", "test"], None, 0.875, 0.716), (["No line-start", "connectives"], 0.106, 0.872, 0.709),
           (["No AI-ward", "words"], 0.167, 0.834, 0.654), (["No human-ward", "words"], 0.382, 0.856, 0.705),
           (["No marker", "words (both)"], 0.488, 0.804, 0.644), (["No", "punctuation"], 0.564, 0.817, 0.654),
           (["Lines", "shuffled"], 1.0, 0.802, 0.548)]


def perturb_bars():
    Wc, Hc = 1600, 600
    L, R, T, B, lo, hi = 100, 1570, 110, 440, 0.4, 0.9
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    legend(b, L + 10, 30, [(MODEL_C, "all test lines"), (SCAT_C, "AI lines hidden mid-article (middle articles)")], 380)
    axes(b, L, R, T, B, (0.4, 0.5, 0.6, 0.7, 0.8, 0.9), Y, "AI-line F1 (test)")
    gw = (R - L) / len(PERTURB); bw = 78
    for i, (lines, share, f1v, mid) in enumerate(PERTURB):
        cx = L + gw * (i + 0.5)
        bars_with_values(b, cx, bw, 8, [f1v, mid], [MODEL_C, SCAT_C], Y, B, 20)
        for j, ln in enumerate(lines):
            b.append(text(cx, B + 36 + j * 26, ln, 21, INK, "middle"))
        b.append(text(cx, B + 92, "—" if share is None else f"{share:.0%} of lines changed", 18, MUTED, "middle"))
    b.append(f'<line x1="{L + gw:.1f}" x2="{L + gw:.1f}" y1="{T - 10}" y2="{B + 100}" stroke="{EDGE}" stroke-width="1.5" stroke-dasharray="6 6"/>')
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("perturb_bars", b, w=Wc, h=Hc)


# slide 13 (replaces perturb_bars on the slide): are the clues enough? Test AI-line F1, T1.
# clues only = logistic regression on hand-made features (runs_final/results/features.md);
# model = KLUE-RoBERTa-large article model, D1, seed 1 (results/large/perturb_s1.md)
CLUE_TEST = [(["Clues only", "hand-made features"], 0.559, GRAY_BAR), (["Model", "original text"], 0.875, MODEL_C),
             (["Model", "clue words removed"], 0.804, SCAT_C), (["Model", "lines shuffled"], 0.802, SCAT_C)]


def clue_test_bars():
    Wc, Hc = 1400, 560
    L, R, T, B, lo, hi = 100, 1370, 60, 420, 0.4, 0.9
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    axes(b, L, R, T, B, (0.4, 0.5, 0.6, 0.7, 0.8, 0.9), Y, "AI-line F1 (test)")
    gw = (R - L) / len(CLUE_TEST); bw = 160
    for i, (lines, v, c) in enumerate(CLUE_TEST):
        cx = L + gw * (i + 0.5)
        b.append(vbar(cx - bw / 2, Y(v), bw, B, c))
        b.append(text(cx, Y(v) - 12, f"{v:.3f}", 28, INK, "middle", "bold"))
        b.append(text(cx, B + 40, lines[0], 25, INK, "middle", "bold"))
        b.append(text(cx, B + 70, lines[1], 22, SEC, "middle"))
    b.append(f'<line x1="{L + gw:.1f}" x2="{L + gw:.1f}" y1="{T - 10}" y2="{B + 85}" stroke="{EDGE}" stroke-width="1.5" stroke-dasharray="6 6"/>')
    b.append(text(R, B + 120, "Model: KLUE-RoBERTa-large article model (linear head, seed 1). Clue words: 40 marker words chosen on the train split.", 18, MUTED, "end"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("clue_test_bars", b, w=Wc, h=Hc)


# slide 14: the new head (line vs article mean + BiLSTM) against the linear head, same encoder, data (D1) and
# evaluation. Seed means (base linear 1 seed, base ctx 2, large linear 3, large ctx 2). (group, metric index)
HEAD = {"base": {"linear": (0.860, 0.663), "ctx": (0.872, 0.711)},
        "large": {"linear": (0.860, 0.671), "ctx": (0.887, 0.743)}}


def head_effect_bars():
    Wc, Hc = 1400, 580
    L, R, T, B, lo, hi = 100, 1370, 110, 440, 0.5, 0.95
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    legend(b, L + 10, 30, [(SCAT_C, "linear head"), (MODEL_C, "new head (contrast + BiLSTM)")], 300)
    axes(b, L, R, T, B, (0.5, 0.6, 0.7, 0.8, 0.9), Y, "AI-line F1 (test)")
    groups = [("base", 0, ["KLUE-RoBERTa-base", "all test lines"]), ("base", 1, ["KLUE-RoBERTa-base", "AI lines hidden mid-article"]),
              ("large", 0, ["KLUE-RoBERTa-large", "all test lines"]), ("large", 1, ["KLUE-RoBERTa-large", "AI lines hidden mid-article"])]
    gw = (R - L) / len(groups); bw = 100
    for i, (m, k, lines) in enumerate(groups):
        cx = L + gw * (i + 0.5)
        bars_with_values(b, cx, bw, 10, [HEAD[m]["linear"][k], HEAD[m]["ctx"][k]], [SCAT_C, MODEL_C], Y, B, 22)
        b.append(text(cx, B + 38, lines[0], 22, INK, "middle", "bold"))
        b.append(text(cx, B + 66, lines[1], 20, SEC, "middle"))
    b.append(f'<line x1="{L + gw * 2:.1f}" x2="{L + gw * 2:.1f}" y1="{T - 10}" y2="{B + 80}" stroke="{EDGE}" stroke-width="1.5" stroke-dasharray="6 6"/>')
    b.append(text(R, B + 115, "Seed means; large linear head 0.825–0.879 over 3 seeds, new head 0.886 / 0.888.", 18, MUTED, "end"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("head_effect_bars", b, w=Wc, h=Hc)


for f in (head_effect_bars, clue_test_bars, perturb_bars, classical_bars, classical_table, encoder_context_bars, hmm_hint_bars, layout_test_bars, llm_bars, lang_words,
          lang_connectives, context_direction_bars, augment_bars, holdout_bars, final_steps_bars, similarity_bars,
          feature_selection_bars, lang_findings, lang_rate_table, clues_vs_encoder_bars):
    f()
print("ok")
