# Figure captions (Dataset section)

Slide order: 1 → 2 → 3 → (4: rewrite example, to be made) → 5 → 6 → 7 → 8.
Figures are 1600×900 SVG with 3200×1800 PNG copies. The SVGs are drawn by `make_dataset_figures.py`, except slides 1 and 3, which were drawn separately.

| Slide | File | Caption |
|---|---|---|
| 1 | `lede_strategy_auroc` | **Document-level detection is near-perfect.** AUROC of a character 2–4-gram classifier separating AI-Hub human news from LEDE AI news, on a shared panel of 328 source articles with one AI version per generation strategy (Gemini 3.1 Flash). Article length alone already reaches up to 0.949. |
| 2 | `task_line_level` | **Task: line-level detection of LLM rewriting.** Given a human-written news article in which some lines may have been rewritten by an LLM, the detector assigns a label to every line (1 = AI-rewritten, 0 = human). |
| 3 | `variant_types` | **Five variant types (2,000 articles each).** Partial rewrites (front, middle, end) replace three consecutive lines; full rewrites replace every line; human articles are unchanged. The middle span starts at a random position in the middle third of the article. |
| 4 | `rewrite_example` (not in Git: contains AI-Hub article text) | **Rewrite, not fill-in.** A middle-variant example (GPT-6 Luna). The generator sees the full article and rewrites only the masked span. Facts and the direct quote (bold) are kept verbatim, while the surrounding wording and sentence structure change (blue). |
| 5 | `pipeline_funnel` | **Article selection.** From 274,105 raw AI-Hub articles, rule-based filtering leaves 118,521 candidates. Stratified sampling by length and category draws 10,000 main and 2,000 reserve articles. Problematic articles are replaced by matching reserves (778 in total), so the final set keeps the original design. |
| 6 | `generators` | **Six LLM generators from three providers.** Top: composition of all 10,000 articles (8,000 AI-rewritten + 2,000 human). Bottom: articles per generator (GPT-6 Luna, Sol and Astra; Claude Sonnet 5.5 and Opus 5.5; Gemini 4 Argon). The generator mix is identical across the train, validation and test splits. |
| 7 | `review_replacements` | **Iterative quality control.** Articles replaced in each of 13 review rounds (778 in total). Main causes: photo captions in body text, character corruption, near-duplicate articles across splits, and generation failures. |
| 8 | `difficulty_lede_vs_ours` | **Same detector, much harder task.** A character 2–4-gram linear classifier reaches AUROC 0.9996 on document-level LEDE vs. AI-Hub detection, but only 0.730 on line-level detection in our test set (AI-line F1 0.559). |

# Figure captions (Results section)

Drawn by `make_results_figures.py`. All numbers are test-set results with thresholds chosen on validation.

| Slide | File | Caption |
|---|---|---|
| 7 | `classical_doc_bars`, `classical_line_bars` | **Classical methods: document-level vs. line-level.** AUROC on validation (light) and test (dark) for the classical methods of each team member. On our data both tasks are hard: the best method reaches 0.708 at document level (human vs. AI-touched article) and 0.730 at line level, far below the 0.9996 seen on LEDE. Different feature types (character n-grams, stylistic features, morpheme n-grams) all level off at 0.71–0.73. Dashed line: random (0.5). |
| 7 (backup) | `classical_table` | Full table of the slide 7 methods with member, AUROC and AI-line F1 for validation and test. |
| 8 | `encoder_context_bars` | **Encoder and context.** Test AI-line F1. Squares: model input (dark = target line). |
| 9 (left) | `hmm_hint_bars` | **A rule can replace context.** Test AI-line F1. Adding HMM smoothing ("AI lines come in a row") to the target-line-only model matches the context models. |
| 9 (right) | `layout_test_bars` | **Contiguity test.** AI-line F1 on 228 test articles, each shown with three AI lines placed contiguously and scattered. Bold: drop from contiguous to scattered. Whole article: mean of 3 seeds. |
| 10 | `llm_lora_bars` | **LLM + LoRA vs. encoders.** Test AI-line F1. Kanana-2 1.3B is fine-tuned with LoRA (19M trained parameters, 1 epoch). KoELECTRA and Kanana: Minseo's final runs; KLUE-RoBERTa: earlier runs, to be replaced by the final notebook. |
| 11 (top) | `lang_words` | **Words that give AI lines away.** Log-odds z-score of words in fully AI-rewritten articles vs. human articles (train split, words seen at least 30 times); both cover every line position. |
| 11 (bottom) | `lang_connectives` | **Each generator has its own habits.** Lines starting with 아울러 ("additionally") or 특히 ("especially"), per 1,000 lines. |
