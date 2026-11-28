"""Report text (English). Each entry: (kind, payload). Kinds: title, meta, abs, cols, h1, h2, p, eq, cap, table, ref.
**bold** inside text is rendered bold. WAIT marks results that are not in yet.
"""
WAIT = "[결과기다리는중]"
C = []
add = lambda kind, *a: C.append((kind,) + a)

add("title", "Which Lines Did the LLM Rewrite? Line-Level Detection of AI Rewriting in Korean News Articles")
add("meta", "Team 9 (PLCM): 문성민, 박세용, 임재민, 최민서")
add("meta", "Unstructured Data Analysis, Hanyang University, Fall 2026")
add("abs", "**Abstract.** " + WAIT + " (to be written once all results are final)")
add("cols")

# ------------------------------------------------------------------ 1
add("h1", "1. Introduction")
add("h2", "1.1 Background: the limits of document-level detection")
add("p", "As LLMs become everyday writing tools, it is now common to rewrite only part of a human-written text with an LLM. "
         "A reporter polishing a few sentences of a draft is closer to real editing than an LLM writing a whole article. "
         "Yet most AI-text detection work and datasets treat detection as document-level binary classification: was this text "
         "written by a human or by AI? That setting cannot say which part of a human text was produced by AI.")
add("p", "Document-level detection also turned out to be easy. We classified human Korean news (AI-Hub) against LLM-generated "
         "news (LEDE) with character 2–4-grams and logistic regression (SGD). On a held-out panel, all four LEDE generation "
         "strategies reached AUROC 0.996–1.000. Article length alone reached 0.588–0.949. Even after matching format and length "
         "and removing sentence length, digit and punctuation features, 16 features on part of speech, sentence endings and lexical "
         "diversity still gave AUROC 0.80 (gradient boosting). The two sources differ in length and format before style, so a model "
         "can identify the source without learning style. Such data cannot separate good detection methods from weak ones (Figure 1).")
add("fig", "difficulty_lede_vs_ours", "Figure 1. The same character n-gram detector reaches AUROC 0.9996 on document-level LEDE vs AI-Hub detection but only 0.730 on line-level detection in our test set (AI-line F1 0.559).", 0.47)
add("h2", "1.2 Research questions and outline")
add("p", "We therefore change the task: when an LLM rewrites some lines of a human article, find which lines were rewritten. "
         "Starting from the same source article and changing wording but not facts removes cues that come from source or content "
         "differences, and leaves only the difference in the sentences themselves (Figure 2).")
add("fig", "task_line_level", "Figure 2. Task: given a human article in which some lines may have been rewritten by an LLM, the detector labels every line (1 = AI-rewritten, 0 = human).", 0.6)
add("p", "We ask three questions. (1) Can n-gram representations and feature selection from the course find the small stylistic "
         "differences of partial rewriting? (2) Do language-model predictability (perplexity) or semantic similarity separate the "
         "two ways of writing? (3) When context improves detection, does the gain reflect linguistic signals in the line itself or "
         "the contiguous structure of rewritten lines in an article?")
add("p", "Section 2 reviews related work, Section 3 describes the PLCM dataset we built, and Section 4 defines the task and "
         "evaluation. Section 5 applies classical text-analysis methods, Section 6 studies pretrained encoders and context, and "
         "Section 7 analyses where the context gain comes from and how far it generalises. Section 8 presents the final model and "
         "Section 9 concludes.")

# ------------------------------------------------------------------ 2
add("h1", "2. Related Work")
add("p", "LEDE [2] provides Korean news written by several generators and strategies and is the natural starting point for this "
         "domain. As Section 1.1 shows, however, comparing texts produced and collected by different pipelines requires checking "
         "format differences between sources first. Zhang et al. [3] (MixSet) study mixed authorship, where AI revises human text or "
         "the reverse, and show that small edits make detection hard. SeqXGPT [4] detects AI text at sentence level using language-"
         "model log-probabilities as features. Binoculars [7] detects AI text without training from the ratio of two language models’ "
         "perplexities. We bring this line of work to line-level rewriting in Korean news and compare classical representations, "
         "language-model probabilities and pretrained encoders under one dataset and one evaluation protocol. Because the unit and "
         "data differ, we do not compare our scores with published numbers.")

# ------------------------------------------------------------------ 3
add("h1", "3. Dataset: PLCM v8")
add("h2", "3.1 Source articles and preprocessing")
add("p", "Source articles are newspaper articles from the AI-Hub ‘Document Summarization Text’ corpus [1], published in 2017–2019, "
         "before the release of ChatGPT (November 2022); we treat them as human-written. We used only the article bodies, not the "
         "summaries. We removed non-body text (titles, subtitles, bylines, outlet names, photo captions) and did not change any fact "
         "or wording. Only articles with at least 10 lines after preprocessing were kept.")
add("p", "From 274,105 raw articles, rule-based filtering left 118,521 candidates, from which we drew 10,000 main and 2,000 reserve "
         "articles by stratified sampling on topic and length. All 10,000 articles are distinct, and each is assigned exactly one of "
         "five rewrite types: if both the original and a rewrite of the same article were included, a model could memorise their "
         "difference. Topics are general 4,000, economy 2,105, society 1,220, politics 1,125, IT/science 1,040 and sports 510; "
         "lengths are 10–14 lines 5,500, 15–19 lines 2,500 and 20+ lines 2,000 (mean 15.3 lines, range 10–51). The 2,403 articles "
         "used in pilot studies were excluded.")
add("h2", "3.2 Five rewrite types")
add("p", "human articles are unchanged; full articles have every line rewritten; front, middle and end articles have three "
         "consecutive lines rewritten: the first three, the last three, or three lines starting at a random position between about "
         "one third and two thirds of the article. Each type has 2,000 articles (Table 1). Of 153,487 lines, 48,572 (31.6%) are AI "
         "lines. In a partial rewrite only 3 of about 15 lines change, so the article as a whole is nearly identical to the original (Figure 3).")
add("fig", "variant_types", "Figure 3. Five rewrite types, 2,000 articles each. front, middle and end rewrite three consecutive lines; full rewrites every line; human is unchanged.", 0.6)
add("cap", "Table 1. Rewrite types")
add("table", [2300, 3100, 1500, 1700], [["Type", "Rewritten lines", "Articles", "AI lines"],
     ["human", "none", "2,000", "0%"], ["full", "all", "2,000", "100%"], ["front", "first 3", "2,000", "19.5%"],
     ["middle", "middle 3", "2,000", "19.5%"], ["end", "last 3", "2,000", "19.5%"]])
add("h2", "3.3 Rewriting procedure")
add("p", "If an LLM fills three masked lines from the surrounding context alone, it invents content that was not in the original, "
         "and a detector can then find changed content instead of changed style. We therefore gave the generator the original three "
         "lines and asked it to rewrite the wording while keeping the facts. This matches how people actually use LLMs: they hand over "
         "a draft and ask for it to be revised.")
add("p", "Every generator received the same prompt, one independent request per article. The prompt asks the model to keep facts, "
         "names, organisations, dates, numbers with units and the order of events; to add nothing that is not in the original; to "
         "keep direct quotations verbatim; not to leave any non-quoted sentence identical to the original while keeping its length and "
         "information; not to avoid common news words such as ‘등’ or ‘통해’ or reporting verbs such as ‘말했다’; and to output the "
         "same number of lines as the original.")
add("p", "Table 2 shows a middle example. The facts (Honda, Peugeot, Renault; “four years like forty”; BMW’s ‘M’ division in 1972) "
         "and the quotation remain, but the linking and vocabulary change. A detector must find the three lines whose style changed "
         "inside an otherwise human article.")
add("cap", "Table 2. Rewrite example (middle, GPT-6 Luna)")
add("table", [4300, 4300], [["Original", "AI rewrite"],
     ["혼다와 푸조, 르노 등 쟁쟁한 경쟁 차종을 따돌리고 얻은 성과로, 자동차업계에선 “40년 같은 4년”이라는 말이 나왔다.",
      "혼다·푸조·르노 등 유력 경쟁 차종을 앞선 결과였고, 자동차업계에서는 “40년 같은 4년”이라는 표현이 나왔다."],
     ["역사가 일천한 N이 전통 깊은 자동차 브랜드들을 제쳤다는 의미에서다.", "이는 출범 역사가 짧은 N이 오랜 전통을 지닌 자동차 브랜드를 넘어섰다는 뜻이다."],
     ["BMW는 고성능 모델을 책임지는 ‘M’ 부문을 1972년 자회사로 만들어 키웠다.", "BMW는 1972년 고성능 모델을 맡는 ‘M’ 부문을 자회사로 설립해 키웠다."]])
add("h2", "3.4 Generators")
add("p", "The four team members shared generation across six models from three providers (Table 3). Each model’s articles are spread "
         "almost evenly over full, front, middle and end.")
add("cap", "Table 3. Articles per generator")
add("table", [2600, 3400, 2600], [["Provider", "Model", "Articles"], ["OpenAI", "GPT-6 Luna", "2,000"], ["OpenAI", "GPT-6 Sol", "2,000"],
     ["OpenAI", "GPT-6 Astra", "500"], ["Anthropic", "Claude Sonnet 5.5", "2,000"], ["Anthropic", "Claude Opus 5.5", "500"],
     ["Google", "Gemini 4 Argon", "1,000"], ["Human", "AI-Hub original", "2,000"], ["Total", "", "10,000"]])
add("h2", "3.5 Quality control")
add("p", "A shared checker verified line counts, leaked strings such as titles or [MASK], and the number and content of direct "
         "quotations; failed articles were regenerated with the same prompt up to three times. Numbers, units and facts are hard to "
         "check automatically, so flagged articles and a random sample were compared with the originals by hand. Over 13 review "
         "rounds, 778 articles were replaced with reserves (photo captions in the body, broken characters, duplicates across splits, "
         "generation failures). Of the 8,000 AI rewrites, 4,982 passed every check; the 3,018 that kept a review flag were included "
         "after discussion.")
add("p", "Within rewritten spans, 1,862 AI lines are character-identical to the original. Their label records a generation step, but "
         "their text does not differ. About 90% of them contain quotation marks, against about 25% of other lines: the generators "
         "mostly kept direct quotes unchanged. These lines are excluded from the training loss and kept in validation and test, so "
         "that evaluation labels follow the same definition as the dataset. A text-only detector cannot separate them, so keeping "
         "them can only lower the reported recall and F1.")
add("h2", "3.6 Splits")
add("p", "Articles are split into train 7,000, validation 1,500 and test 1,500, with the same type proportions and generator mix in "
         "each split. The detector sees only the article body, never the rewritten positions, the generator or review information. "
         "The test set has 23,028 lines; of its 1,200 AI articles, 676 (56%) come from GPT, 375 (31%) from Claude and 149 (12%) from "
         "Gemini.")

# ------------------------------------------------------------------ 4
add("h1", "4. Task and Evaluation")
add("h2", "4.1 Task")
add("p", "Each line of an article is classified as human (0) or AI-rewritten (1). The detector receives only the article body, "
         "outputs an AI score per line, and labels a line AI when its score exceeds a threshold.")
add("h2", "4.2 Metrics and protocol")
add("p", "The main metric is AI-line F1; AUROC is reported as well. AUROC uses only the ranking of scores and does not depend on a "
         "threshold (ties get average ranks). For F1, the threshold is the one of 197 candidates (the 1–99% quantiles of validation "
         "scores) with the best validation F1, applied unchanged to test. Metrics are computed over all test lines (micro). All models "
         "and settings are chosen on validation, and test is evaluated once. Every model is scored by the same evaluation script.")
add("p", "We also report F1 on middle articles only (middle F1) and the share of lines in human articles that are wrongly labelled AI "
         "(human false-positive rate).")
add("h2", "4.3 Layout-controlled test set (T2)")
add("p", "We call the original splits T1. To study where the context gain comes from, we built T2 from validation and test full "
         "articles whose lines align one-to-one with the original (character similarity of at least 0.3 for every line pair). AI lines "
         "are inserted into the original in one of four layouts: 3 contiguous lines, 3 scattered lines (at least two human lines "
         "between any two), 1 line, and 5 contiguous lines, never in the first or last line. Each article appears in all four "
         "layouts, so layouts can be compared pairwise (228 test articles).")

# ------------------------------------------------------------------ 5
add("h1", "5. Classical Text-Analysis Methods")
add("h2", "5.1 Representations and classifier")
add("p", "Our central model is an n-gram representation with multinomial naive Bayes. Morphological analysis uses Okt, and stop words "
         "are kept: particles, endings and connectives reveal style rather than content, which is what separates AI from human "
         "lines. We compared three units (morpheme 1–2-grams, word 1–2-grams, character 2–4-grams) and three weightings (binary BOW, "
         "count BOW, TF-IDF), nine combinations in total (minimum document frequency 2), with naive Bayes (α = 1). Because the "
         "posterior saturates at 0 or 1 for long inputs, the score is the log ratio")
add("eq", "s(x) = log P(AI) − log P(H) + Σ_w n_w(x) [log P(w | AI) − log P(w | H)]")
add("h2", "5.2 Feature selection")
add("p", "On train only, we computed document frequency (DF), information gain (IG) and χ² for each feature, kept the top k "
         "(k = 500, 2,000, 5,000, 20,000, all) and retrained the same naive Bayes. With the 2×2 table of feature t and class c "
         "(A: t present and c, B: t present and not c, C: t absent and c, D: t absent and not c, N = A + B + C + D):")
add("eq", "IG(t) = −Σ_c P(c) log P(c) + P(t) Σ_c P(c|t) log P(c|t) + P(¬t) Σ_c P(c|¬t) log P(c|¬t)")
add("eq", "χ²(t, c) = N (AD − CB)² / [(A + C)(B + D)(A + B)(C + D)]")
add("h2", "5.3 Other classical methods")
add("p", "Under the same data and protocol we compared three families. Surface form: character 2–4-gram TF-IDF and morpheme n-grams, "
         "each with logistic regression. Stylistic features: part-of-speech ratios and bigrams, comma, quote and digit ratios, and "
         "type-token ratio, plus their difference from the mean of the other lines in the article, with logistic regression. "
         "Probability-based: separate morpheme 3-gram language models (Kneser-Ney) on human and AI training lines, scored by their "
         "log-probability ratio; a morpheme bigram model (add-1) trained on human articles; and the perplexity of KoGPT2 without "
         "training.")
add("h2", "5.4 Results")
add("p", "Binary character 2–4-gram BOW was best among the nine representations (AUROC 0.686, Table 4). TF-IDF ranked lines "
         "reasonably (0.62–0.66) but, with naive Bayes’ default decision (log ratio > 0), labelled almost no line AI (F1 0.001–0.042): "
         "short lines get small TF-IDF weights, and the decision falls back to the prior.")
add("cap", "Table 4. Representations (validation AUROC, naive Bayes)")
add("table", [2900, 1900, 1900, 1900], [["Unit", "BOW (binary)", "BOW (count)", "TF-IDF"], ["Morpheme 1–2-gram", "0.677", "0.671", "0.645"],
     ["Word 1–2-gram", "0.672", "0.670", "0.664"], ["Char 2–4-gram", "**0.686**", "0.681", "0.616"]])
add("p", "Adding feature selection to binary character 2–4-gram BOW (Table 5) raised AUROC from 0.686 to 0.716 when the 1.07 million "
         "features were cut to 20,000. IG and χ² were nearly identical; DF was 0.01–0.06 lower at the same k. Rare n-grams act as "
         "noise, and keeping only features whose rates differ between classes helps on short inputs.")
add("cap", "Table 5. Feature selection (validation AUROC, char 2–4-gram BOW + NB)")
add("table", [1500, 1400, 1400, 1400, 1400, 1500], [["Score", "500", "2,000", "5,000", "20,000", "all"], ["DF", "0.624", "0.658", "0.679", "0.706", "0.686"],
     ["IG", "0.681", "0.701", "0.712", "**0.716**", "0.686"], ["χ²", "0.679", "0.701", "0.711", "**0.716**", "0.686"]])
add("p", "The final setting (binary char 2–4-gram BOW, top 20,000 by IG, naive Bayes) reached test AUROC 0.713 and F1 0.551 (Table 6). "
         "All methods that use the surface of a single line converged to test AUROC 0.709–0.730 and F1 0.543–0.559. Perplexity-based "
         "scores were around 0.6 or below chance.")
add("cap", "Table 6. Classical methods (line level)")
add("table", [3200, 1350, 1350, 1350, 1350], [["Method", "AUROC val", "AUROC test", "F1 val", "F1 test"],
     ["Char n-gram TF-IDF + LR", "0.723", "**0.730**", "0.556", "**0.559**"], ["Char n-gram + IG + NB", "0.716", "0.713", "0.553", "0.551"],
     ["Stylistic features + LR", "0.680", "0.722", "0.527", "0.551"], ["Morpheme n-gram + LR", "0.706", "0.709", "0.544", "0.543"],
     ["n-gram LM log ratio", "0.663", "0.654", "0.514", "0.506"], ["KoGPT2 perplexity", "0.548", "0.587", "0.480", "0.481"],
     ["Bigram perplexity", "0.463", "0.458", "0.478", "0.479"]])
add("h2", "5.5 Results by type")
add("p", "By type (Table 7), full articles reached F1 0.792, but articles with three rewritten lines reached only 0.376–0.471, with end "
         "the hardest. 32.8% of lines in human articles were wrongly labelled AI, because the F1-optimal threshold is set low, "
         "towards recall.")
add("cap", "Table 7. Test results by type (char 2–4-gram BOW + IG 20,000 + NB)")
add("table", [1900, 2200, 2300, 2200], [["Type", "AI-line F1", "AI-line recall", "Human-line FP"], ["full", "0.792", "0.656", "—"],
     ["front", "0.471", "0.704", "0.310"], ["middle", "0.443", "0.677", "0.338"], ["end", "0.376", "0.564", "0.343"], ["human", "—", "—", "0.328"]])
add("p", "The methods still point to the suspicious region. In validation partial rewrites, at least one AI line was found in 96.7% "
         "(front), 95.3% (middle) and 87.3% (end) of articles, and the top-scoring line was an AI line in 63% (front, middle) and 52% "
         "(end) of articles, about three times the 21% of a random pick. What they cannot do well is mark exactly where the span ends.")
add("h2", "5.6 Summary")
add("p", "Character 2–4-grams beat morphemes and words, and binary BOW suits naive Bayes better than TF-IDF. Selecting about 20,000 "
         "features by IG or χ² adds 0.03 AUROC. Whatever the method, the surface of a single line stops at test AUROC 0.71–0.73 and "
         "F1 around 0.55 (question 1). Perplexity is near chance: when the content is the same, predictability alone does not separate "
         "the two ways of writing (question 2).")

# ------------------------------------------------------------------ 6
add("h1", "6. Pretrained Encoders and Context")
add("h2", "6.1 Models")
add("p", "We fine-tuned KLUE-RoBERTa-base [5, 6]. The line model classifies the target line, optionally with neighbouring lines "
         "appended after a separator token. The article model joins the article’s lines with separator tokens into 512-token windows, "
         "averages the token states of each line and scores it with a linear layer; long articles use half-overlapping windows, and "
         "lines covered by several windows get the mean score. Training uses 3 epochs, learning rate 3e-5 and batch size 8 on a Kaggle "
         "T4 GPU. AI lines identical to the original are excluded from the loss.")
add("h2", "6.2 Results")
add("p", "With the same single line as input, the encoder (0.682) is 0.123 above the best classical method (0.559) (Table 8). Wider "
         "context helps further, up to 0.861 for the whole article, with a standard deviation of 0.005 over three seeds; the human "
         "false-positive rate falls from 18.2% to 6.5% (Figure 4). Using only the two preceding lines, as commercial detectors do, gives 0.763, "
         "below ±1 line (0.794) with the same number of context lines: the following context matters too.")
add("cap", "Table 8. Test results by input (KLUE-RoBERTa-base)")
add("table", [3500, 1500, 1700, 1900], [["Input", "F1", "AUROC", "Human FP"], ["Best classical (TF-IDF + LR)", "0.559", "0.730", "—"],
     ["Target line only", "0.682", "0.851", "18.2%"], ["2 preceding lines + target", "0.763", "0.914", "11.5%"], ["±1 line", "0.794", "0.932", "8.6%"],
     ["±2 lines", "0.824", "0.946", "7.1%"], ["Whole article (3 seeds)", "**0.861**", "**0.961**", "**6.5%**"]])
add("fig", "encoder_context_bars", "Figure 4. Changing one thing at a time: the model (Step 3) and how much of the article it reads (Step 4). Test AI-line F1; squares show the model input (dark = target line).", 1.0)
add("h2", "6.3 Comparison with other models")
add("p", "Under the same protocol, KoELECTRA-small with whole-article input reached 0.810, and Kanana-2 1.3B with LoRA [9] (18.7M "
         "trained parameters, one epoch) reached 0.800; Kanana is a decoder, so each line sees only the preceding context. Without "
         "training, Qwen2.5-1.5B perplexity and Binoculars [7] scores, computed on the line alone and with preceding context, gave "
         "AUROC 0.49–0.53, at chance; comparing the mean scores of full and human articles gave 0.44–0.53. When the facts stay the "
         "same, probabilities barely differ, so this task needs a trained classifier. KLUE-RoBERTa-large: " + WAIT + ".")

# ------------------------------------------------------------------ 7
add("h1", "7. Where the Context Gain Comes From")
add("h2", "7.1 Layout-controlled test")
add("p", "Partial rewrites change three contiguous lines and full rewrites change every line, so a context model can learn that AI "
         "lines are neighbours. On T2 we compared the same three AI lines placed contiguously and scattered (Figure 5). The line-only "
         "model barely changed (−0.008), while every context model lost 0.25–0.29.")
add("fig", "layout_test_bars", "Figure 5. The same three AI lines placed contiguously or scattered (T2 test, 228 articles). Bold: drop from contiguous to scattered. Whole article: mean of 3 seeds. Threshold fixed on T1 validation.", 1.0)
add("p", "To test the cause we added an HMM as a reference. It treats the line model’s scores as observations of two hidden states, "
         "human and AI, with transition probabilities counted on training labels; its temperature and threshold are set on validation. "
         "It never reads the neighbouring text; it only adds the rule that neighbouring lines tend to share a label. Still, it raised "
         "T1 F1 from 0.682 to 0.831, the level of the context models, and dropped like them when lines were scattered (−0.271). Much "
         "of the context gain therefore comes from layout rather than from linguistic signals in the line (question 3). Part of it "
         "does come from content: the whole-article model is above the HMM (0.861 vs 0.831) and makes fewer false positives.")
add("h2", "7.2 Layout augmentation")
add("p", "To reduce the reliance on layout we built augmented training sets from train articles only. D1 (+2,246 articles) inserts "
         "1–5 AI lines into the original, contiguously or apart. D2 (+6,629) adds 4,383 such articles and 2,246 full articles in "
         "which 1–4 lines were turned back to the original. The original training set is D0.")
add("fig", "augment_bars", "Figure 6. Whole-article model trained on D0, D1 and D2 (test). Dashed line: the target-line-only model on the scattered layout (0.609).", 1.0)
add("p", "D1 kept T1 performance and raised scattered-layout F1 from 0.340 to 0.471, with a human false-positive rate of 5.8% (Figure 6). D2 raised it to 0.537 but lost 0.036 on "
         "T1 and raised false positives from 6.5% to 8.1%: more augmentation brings larger gains and larger costs. The scattered layout stays below "
         "the line-only model (0.609), so the problem is reduced, not solved. The line model did not change with D2 (0.682 → 0.684).")
add("h2", "7.3 Unseen providers")
add("p", "We removed one provider’s AI articles from training (human articles kept) and evaluated on that provider’s test articles, "
         "with the threshold chosen on validation without that provider. F1 fell from 0.875 to 0.688 for GPT (−0.186), from 0.876 to "
         "0.803 for Claude (−0.073) and from 0.880 to 0.720 for Gemini (−0.160), while the other providers stayed at 0.854–0.874. "
         "The detector partly memorises each provider’s style. Removing GPT also removes 56% of the AI training articles, so its drop "
         "mixes two causes; Gemini is only 12% and still drops sharply (Figure 7).")
add("fig", "holdout_bars", "Figure 7. F1 on one provider's test articles when that provider is seen in training or held out. Thresholds are chosen on validation without the held-out provider.", 0.68)
add("h2", "7.4 What gives AI lines away")
add("p", "We compared the 21,513 lines of human training articles with the 20,575 lines of full rewrites (lines identical to the "
         "original excluded). Both cover every line position, so positional effects such as lead or quotation lines do not enter. "
         "We computed log-odds z-scores with an informative Dirichlet prior [8] (α₀ = 1000, words seen at least 30 times) and "
         "counted occurrences per 1,000 lines (Figure 8, Table 9).")
add("fig", "lang_words", "Figure 8. Words most typical of human lines (left) and AI lines (right): log-odds z-score, human articles vs full rewrites (train).", 1.0)
add("cap", "Table 9. Occurrences per 1,000 lines (train, human vs full)")
add("table", [3000, 1500, 1500, 2600], [["Expression", "Human", "AI", "Ratio"], ["관계자 (an official)", "27.9", "15.7", "human 1.8×"],
     ["따르면 (according to)", "24.1", "15.1", "human 1.6×"], ["ends in 말했다/밝혔다 (said)", "109.1", "76.3", "human 1.4×"],
     ["여러 (several)", "4.6", "18.1", "AI 3.9×"], ["뒤 (after)", "8.3", "28.2", "AI 3.4×"], ["가운데 (amid)", "12.8", "28.5", "AI 2.2×"],
     ["line has a digit", "510.5", "509.4", "same"]])
add("p", "AI keeps the numbers, that is the facts, and changes how they are told: source attributions are 1.4–1.8 times rarer, and "
         "words that link events (뒤, 가운데) or generalise (여러) are 2.2–3.9 times more frequent. Providers also have their own "
         "habits: Gemini starts 43.3 lines per 1,000 with ‘아울러’ (additionally), 12 times the human rate of 3.5 (Figure 9), which fits its large "
         "drop in Section 7.3. These readings come from frequency differences; we did not verify them line by line against the "
         "originals. Comparing partial rewrites instead would mix in position: AI lines then look three characters longer, but with "
         "positions matched there is no difference (69.8 vs 69.7 characters).")
add("fig", "lang_connectives", "Figure 9. Lines starting with 아울러 (additionally), per 1,000 lines, by generator (train).", 0.47)
add("h2", "7.5 Input-removal test")
add("p", "We feed the final model modified test articles (marker words removed, line-initial connectives removed, punctuation "
         "removed, line order shuffled) and measure the change in F1. Marker words are chosen on train only. " + WAIT)

# ------------------------------------------------------------------ 8
add("h1", "8. Final Model")
add("p", "The final model averages article models trained on different data and adds the HMM. The current ensemble has six "
         "KLUE-RoBERTa-base article models (D0 with three seeds, D1, D2 with two seeds), whose log-odds are averaged without weights. "
         "The ensemble alone reaches T1 F1 0.876; with the HMM it reaches 0.883 with a human false-positive rate of 3.9%. The "
         "combination was chosen by validation F1 (Figure 10). Final configuration with KLUE-RoBERTa-large: " + WAIT + ".")
add("p", "The HMM gives the best result on contiguous edits but lowers scattered-layout F1 from 0.430 to 0.268. We therefore report "
         "both a setting that assumes contiguous edits (ensemble + HMM) and one that does not (ensemble only).")
add("fig", "final_steps_bars", "Figure 10. Test AI-line F1 from the best classical method to the current final model. Ensemble: mean log-odds of six KLUE-RoBERTa-base article models; HMM settings chosen on validation.", 1.0)
add("p", "Most remaining errors are in middle articles. Grouping AI lines by character similarity to the original line they replaced, "
         "lines that differ strongly from the original (similarity below 0.5) are recalled at 0.75 in middle articles but 0.95 in full "
         "articles, and lines nearly identical to the original (0.95 or above) are only 4% of middle AI lines. Position between human "
         "lines, not closeness to the original, explains most misses (Figure 11). A logistic regression on hand-made features (marker words, "
         "endings, connectives, length, position, article-level word balance) reached only test F1 0.559.")
add("fig", "similarity_bars", "Figure 11. Recall of AI lines by character similarity to the original line they replaced, in full and middle articles (6-model ensemble, test).", 1.0)

# ------------------------------------------------------------------ 9
add("h1", "9. Conclusion and Limitations")
add("p", "We built a dataset for finding lines whose wording, but not facts, was rewritten by an LLM, and compared methods step by "
         "step from classical models (F1 0.559) to a whole-article encoder (0.861) and an ensemble with an HMM (0.883). Classical "
         "methods stop at AUROC 0.71–0.73 on the surface of a single line, and perplexity-based and training-free LLM scores are near "
         "chance. Context raises performance sharply, but much of that gain comes from the layout of contiguous AI lines. Layout "
         "augmentation reduces this reliance at some cost on the original test. The detector partly memorises provider style, and AI "
         "rewriting keeps the facts while using fewer source attributions and more linking words.")
add("p", "Limitations: the data are synthetic, produced by one rewriting instruction and six generators, and include flagged articles "
         "and AI lines identical to the original; the results do not extend to natural co-writing or other generators. Unseen "
         "providers cost 0.07–0.19 F1. Middle F1 did not reach our target of 0.70 (best 0.688). Future work: more training providers, "
         "a systematic study of layout augmentation, and validation on articles actually edited by reporters. " + WAIT + " (to be "
         "revised with the final model)")

add("h1", "References")
for r in ["[1] AI-Hub. Document Summarization Text (문서요약 텍스트). https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=97",
          "[2] DSAIL-SKKU. LEDE official repository. https://github.com/DSAIL-SKKU/LEDE",
          "[3] Zhang, Q. et al. (2024). LLM-as-a-Coauthor: Can Mixed Human-Written and Machine-Generated Text Be Detected? Findings of NAACL 2024, 409–436.",
          "[4] Wang, P. et al. (2023). SeqXGPT: Sentence-Level AI-Generated Text Detection. EMNLP 2023.",
          "[5] Park, S. et al. (2021). KLUE: Korean Language Understanding Evaluation. NeurIPS Datasets and Benchmarks Track.",
          "[6] Liu, Y. et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692.",
          "[7] Hans, A. et al. (2024). Spotting LLMs with Binoculars: Zero-Shot Detection of Machine-Generated Text. ICML 2024.",
          "[8] Monroe, B. L., Colaresi, M. P., & Quinn, K. M. (2008). Fightin’ Words: Lexical Feature Selection and Evaluation for Identifying the Content of Political Conflict. Political Analysis, 16(4), 372–403.",
          "[9] Hu, E. J. et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022."]:
    add("ref", r)
