"""Report text (English version of the team's Korean report). Each entry: (kind, payload).
Kinds: title, meta, abs, cols, h1, h2, p, eq, cap, table, fig, ref. **bold** inside text is rendered bold.
"""
C = []
add = lambda kind, *a: C.append((kind,) + a)

add("title", "Which Lines Did the LLM Rewrite? Line-Level Detection of AI Rewriting in Korean News Articles")
add("meta", "Team 9 (PLCM) · Unstructured Data Analysis, Hanyang University, Fall 2026")
add("meta", "문성민 (moonsm0614s@gmail.com) · 박세용 ([email]) · 임재민 (limturkey35@hanyang.ac.kr) · 최민서 (chlalstj0501@gmail.com)")
add("meta", "Code and results: https://github.com/JAEMINII/NLP_Team_Project_PLCM")
add("abs", "**Abstract.** Rewriting only part of a text with an LLM has become common, yet most AI-generated text detection "
           "treats the task as document-level classification of a whole text as human or AI. In practice, human-written Korean "
           "news (AI-Hub) and LLM-generated news (LEDE) are separated with AUROC above 0.996 by a character n-gram classifier "
           "alone, and even after format and length are controlled, 16 stylistic features still reach 0.80, which makes detection methods hard to compare. We build PLCM, a dataset "
           "in which an LLM rewrote some lines of human-written articles while keeping the facts (10,000 articles, 153,487 lines, "
           "six generators from three providers), and study line-level detection: finding which lines were rewritten. "
           "Classical methods from the course (n-gram representations, feature selection, naive Bayes) stop at AUROC 0.71–0.73 "
           "and F1 0.56 when they see only the surface of a single line, and perplexity and training-free LLM scores are close to "
           "random. A pretrained encoder (KLUE-RoBERTa) that reads the whole article reaches F1 0.86. In a layout-controlled test, "
           "however, context models lose more than 0.25 when the same AI lines are scattered, and an HMM rule that does not read "
           "the neighbouring lines shows the same gain and the same loss. Much of the context gain therefore comes from the layout, "
           "namely that AI lines are adjacent. On providers unseen in training, performance drops by 0.07–0.19. The language "
           "analysis shows that the AI keeps the facts while using fewer source attributions and more words that link events. "
           "Targeting the weakness this analysis revealed, AI lines hidden between human lines, we designed an output layer that "
           "compares each line with the article average and learns line order. It raised the F1 on middle-inserted lines from "
           "0.67 to 0.74, and the final ensemble reached F1 0.910 with a human-article false-positive rate of 2.7%.")
add("cols")

# ------------------------------------------------------------------ 1
add("h1", "1. Introduction")
add("h2", "1.1 Background: the limits of document-level detection")
add("p", "As large language models (LLMs) are widely used as writing tools, it has become common to polish or rewrite only part "
         "of a human-written text with an LLM. A reporter changing a few sentences of a draft is closer to real editing than an "
         "LLM writing a whole article from scratch. Yet most AI-generated text detection studies and datasets so far address "
         "document-level binary classification: was a document written by a human or by AI? In this setting one cannot tell "
         "which part of a human-written text the AI produced.")
add("p", "Document-level detection also turned out to be relatively easy. We classified human-written Korean news (AI-Hub) "
         "against LLM-generated news (LEDE [2]) with character 2–4-grams and an SGD classifier with logistic loss. On a "
         "separate evaluation panel, AUROC was 0.996–1.000 for all four LEDE generation strategies (ib, ng, we, sc). Moreover, on the LEDE we-strategy data (11,396 pairs), after removing format markers, "
         "matching the length of each human–AI pair from the same source and dropping sentence-length, digit and punctuation "
         "features, 16 features on part-of-speech ratios, sentence endings, lexical diversity and connective and quotation "
         "expressions still reached AUROC 0.80 (gradient boosting)[[fn:The 16 features: connective frequency, quotation-verb "
         "frequency; ratios of nouns, proper nouns, verbs, adjectives, adverbs, conjunctive adverbs, particles, endings, foreign "
         "words and Chinese characters; sentence endings per sentence; sentence-ending diversity; morpheme MATTR; content-word "
         "MATTR. Code: experiments/minseo/초기 실험.py in the repository.]]. Because human and AI texts are already easy to "
         "separate at document level, such data cannot compare detection methods (Figure 1).")
add("fig", "difficulty_lede_vs_ours", "Figure 1. The same character n-gram detector reaches AUROC 0.9996 on document-level LEDE vs AI-Hub detection but only 0.730 on line-level detection in our test set (AI-line F1 0.559).", 0.47)
add("h2", "1.2 Research questions and outline")
add("p", "We therefore change the question and take line-level detection as the main task: when an LLM rewrites some lines of a "
         "human-written article, find which lines were rewritten. Rewriting that keeps the topic and facts of the source reduces "
         "cues that rely on source or content differences, and because every article starts from the same source and only some "
         "lines change, cues shared across the whole document almost disappear and only the difference in the sentences remains.")
add("p", "We ask four research questions. First, can the n-gram representations and feature selection taught in the course "
         "find the small stylistic differences of partial rewriting? Second, do training-free signals reveal the rewritten "
         "lines; that is, are AI-rewritten lines easier for a language model to predict, or do they differ in meaning from the "
         "source? Third, does the gain from adding context come from linguistic signals in the line itself or from the layout "
         "within the article, namely that AI lines are adjacent? Fourth, what does the detector learn, and does fixing the "
         "weakness revealed by that analysis improve performance?")
add("p", "Section 2 reviews related work and Section 3 describes the PLCM dataset we built for this problem. Section 4 defines "
         "the task and the evaluation, and Section 5 analyses the results of applying classical text-analysis techniques from "
         "the course (BOW, n-grams, TF-IDF, feature selection, naive Bayes). Section 6 covers pretrained models and the effect "
         "of context input. Section 7 analyses the cause and generalisation of that effect and improves the model based on the "
         "analysis. Section 8 gives conclusions and limitations.")

# ------------------------------------------------------------------ 2
add("h1", "2. Related Work")
add("p", "LEDE [2] provides news detection data built with several generators and strategies and is a starting point for the "
         "news domain. However, as in our initial experiment, when comparing texts produced and collected by different "
         "procedures, format differences between sources must also be checked. The MixSet study of Zhang et al. (2024) [3] "
         "examined mixed authorship, where AI revises human text or humans revise AI text, and showed that small edits make "
         "detection hard.")
add("p", "SeqXGPT by Wang et al. (2023) [4] uses language-model log-probabilities as features for sentence-level AI detection. "
         "We connect this line of work to line-level rewriting in Korean news, first comparing classical representations with "
         "language-model and semantic representations. Because the unit and data differ from prior work, we do not use "
         "published scores for direct comparison.")

# ------------------------------------------------------------------ 3
add("h1", "3. Dataset: PLCM v8")
add("h2", "3.1 Source articles and preprocessing")
add("p", "We built the dataset ourselves by having an AI rewrite parts of human-written articles. Source articles are "
         "newspaper articles from the AI-Hub ‘Document Summarization Text’ dataset [1], published in 2017–2019. This period "
         "precedes the release of ChatGPT in November 2022, before generative AI was used to write news, so the sources can be "
         "regarded as human-written. The dataset was originally built for summarisation, but we did not use the summaries and "
         "rewrote only the article bodies. We removed only non-body text such as titles, subtitles, bylines, outlet names and "
         "photo captions to create clean_body, and did not change any fact or wording in the body. The body keeps the units "
         "into which the source data are already divided, which we call ‘lines’. Of the 30,712 lines in the human source "
         "articles, 99.0% consist of a single sentence. Only articles with at least 10 lines after preprocessing were used.")
add("p", "All 10,000 source articles are different, and each article was assigned only one of the five rewrite types. If the "
         "source and its rewrite were both included, a model could memorise the difference between the two versions. Instead, "
         "we used stratified sampling so that topic and length distributions are similar across rewrite types and generators. "
         "Topics are general 4,000 articles, economy 2,105, society 1,220, politics 1,125, IT/science 1,040 and sports 510. "
         "Lengths are 10–14 lines for 5,500 articles, 15–19 lines for 2,500 and 20 lines or more for 2,000, with a mean of 15.3 "
         "lines (10–51). The 2,403 source articles used in pilot and preliminary experiments were excluded from the candidates.")
add("h2", "3.2 Five rewrite types")
add("p", "Each article belongs to one of the five types in Table A. human is the unchanged source, full has the whole body "
         "rewritten, and front, middle and end have only three consecutive lines rewritten by an LLM. front changes the first "
         "three lines and end the last three; middle picks a random start position between about 1/3 and 2/3 of the article "
         "length and changes three lines in the middle. There are 2,000 articles of each type.")
add("cap", "Table A. Five rewrite types")
add("table", [2000, 3000, 1600, 1600], [["Type", "Rewritten lines", "Articles", "AI lines"],
    ["human", "none (unchanged)", "2,000", "0%"], ["full", "whole body", "2,000", "100%"],
    ["front", "first 3 lines", "2,000", "19.5%"], ["middle", "3 middle lines", "2,000", "19.5%"],
    ["end", "last 3 lines", "2,000", "19.5%"]])
add("p", "Of all 153,487 lines, 48,572 (31.6%) were rewritten by AI. In partially rewritten articles only three of about "
         "fifteen lines, roughly 20%, are AI lines, so the article as a whole is almost identical to the source.")
add("h2", "3.3 Rewriting method")
add("p", "If three lines are masked with [MASK] and an LLM fills the blank from the surrounding context only, it invents "
         "content that was not in the source. A detector might then find where the content changed rather than the style. We "
         "therefore gave the generator the three original lines in the masked position and asked it to keep the facts and "
         "rewrite only the wording. This also matches real use, where a person hands a draft to an AI and asks it to revise it.")
add("p", "Every generator received the same prompt, with each article sent as an independent request (partial rewriting "
         "rewrite_partial_v8, full rewriting rewrite_full_v8). The main instructions are as follows. Keep facts, names of "
         "people and organisations, dates, numbers and units, and the order of events, and add nothing that is not in the "
         "source. Keep direct quotations in double quotes verbatim, including punctuation. Do not leave sentences outside "
         "quotations identical to the source, but keep a similar amount of information and length. Do not deliberately avoid "
         "common news words such as 등 (‘and so on’) and 통해 (‘through’) or quotation verbs such as 말했다 (‘said’). Output the "
         "same number of lines as the source; the order of lines or the distribution of information within the span may change.")
add("p", "Table B is a real middle-type example. The line just before (“독일 유력 자동차전문지인 아우토빌트의 자매지 …”) and the line "
         "after are unchanged, and only the three middle lines changed. All facts of the source (Honda, Peugeot, Renault; "
         "“40년 같은 4년”; BMW’s ‘M’ division in 1972) and the quotation remain, but the way sentences are linked and the "
         "vocabulary changed. The detector must find such a point where only three lines in an article change style.")
add("cap", "Table B. Rewrite example (middle type, GPT-6 Luna)")
add("table", [4300, 4300], [["Original", "AI rewrite"],
    ["혼다와 푸조, 르노 등 쟁쟁한 경쟁 차종을 따돌리고 얻은 성과로, 자동차업계에선 “40년 같은 4년”이라는 말이 나왔다.",
     "혼다·푸조·르노 등 유력 경쟁 차종을 앞선 결과였고, 자동차업계에서는 “40년 같은 4년”이라는 표현이 나왔다."],
    ["역사가 일천한 N이 전통 깊은 자동차 브랜드들을 제쳤다는 의미에서다.",
     "이는 출범 역사가 짧은 N이 오랜 전통을 지닌 자동차 브랜드를 넘어섰다는 뜻이다."],
    ["BMW는 고성능 모델을 책임지는 ‘M’ 부문을 1972년 자회사로 만들어 키웠다.",
     "BMW는 1972년 고성능 모델을 맡는 ‘M’ 부문을 자회사로 설립해 키웠다."]])
add("h2", "3.4 Generators")
add("p", "Generation was split among the four team members, using six models from three families (Table C). Each model’s "
         "articles are spread almost evenly over the full, front, middle and end types, so no model is concentrated in a "
         "particular type.")
add("cap", "Table C. Articles per generator")
add("table", [2600, 3400, 2600], [["Family", "Model", "Articles"], ["GPT-6", "Luna", "2,000"], ["GPT-6", "Sol", "2,000"],
    ["GPT-6", "Astra", "500"], ["Claude", "Sonnet 5.5", "2,000"], ["Claude", "Opus 5.5", "500"],
    ["Gemini", "Gemini 4 Argon", "1,000"], ["Human source (human)", "AI-Hub", "2,000"], ["**Total**", "", "**10,000**"]])
add("h2", "3.5 Quality control")
add("p", "Generated outputs were checked with the team’s shared quality-control code. It automatically checks whether the "
         "number of output lines is correct, whether strings such as titles, explanations or [MASK] were mixed in, and whether "
         "the number and content of direct quotations match the source; failed articles were regenerated with the same prompt "
         "up to three times. Because preservation of numbers, units and facts is hard to judge automatically, flagged articles "
         "and a random sample were compared with the source by hand. All 8,000 AI rewrites passed the automatic checks before use.")
add("p", "Within the rewritten spans, 1,862 AI lines were identical to the source character for character (train 1,248, "
         "validation 304, test 310), mostly quotations that the generator was told to keep. These lines passed through the AI "
         "but are identical to the source, so they cannot be told apart from human lines by text alone. The team rule excludes "
         "them from training only and keeps them in validation and test. In test they are 4.3% of AI lines. The prediction "
         "target is the rewriting history; it is not a judgement that proves the factuality of the content or the authorship "
         "of a particular writer.")
add("h2", "3.6 Splits")
add("p", "We split by source article into train 7,000, validation 1,500 and test 1,500 articles, with the five types in equal "
         "proportion within each split (1,400/300/300 per type). The detector receives only the article body, not the mask "
         "position, the generator or quality-control information.")

# ------------------------------------------------------------------ 4
add("h1", "4. Task Definition and Evaluation")
add("h2", "4.1 Task")
add("p", "The task is line-level binary classification: decide whether each line of an article was written by a human (0) or "
         "rewritten by AI (1). The detector receives only the article body, outputs an AI score for every line, and labels lines "
         "above a threshold as AI lines. All lines of human articles are 0, all lines of full articles are 1, and in front, "
         "middle and end articles only the three changed lines are 1.")
add("h2", "4.2 Metrics and rules")
add("p", "The main metric is AI-line F1, and AUROC is reported as a threshold-free secondary metric. AI lines are the positive "
         "class; each line gets an AI score s and is labelled AI when s is at least the threshold t.")
add("eq", "Precision = TP / (TP + FP),  Recall = TP / (TP + FN)")
add("eq", "F1 = 2 · Precision · Recall / (Precision + Recall) = 2TP / (2TP + FP + FN)")
add("p", "TP is the number of AI lines labelled AI, FP the number of human lines wrongly labelled AI, and FN the number of "
         "missed AI lines. The threshold is the one with the highest validation F1 among 197 quantiles (1–99%) of the "
         "validation scores, and it is applied unchanged to test.")
add("eq", "t* = argmax_t F1_val(t),  t ∈ {q_1%, q_1.5%, …, q_99%}")
add("p", "AUROC is the probability that a randomly chosen AI line scores higher than a randomly chosen human line, computed "
         "from rank sums.")
add("eq", "AUROC = ( Σ_{i ∈ AI} R_i − n₁(n₁ + 1)/2 ) / (n₁ · n₀)")
add("p", "n₁ and n₀ are the numbers of AI and human lines, and R_i is the rank of line i when all lines are sorted by score "
         "(ties get the average rank). Metrics are computed over all test lines pooled together (micro). Models, settings and "
         "thresholds were all chosen on validation, and test was not used for selection. We also report F1 on middle articles "
         "only (middle-line F1) and the share of lines in human articles wrongly labelled AI (human-article false-positive rate).")

# ------------------------------------------------------------------ 5
add("h1", "5. Classical Text-Analysis Techniques")
add("h2", "5.1 Preprocessing and representation")
add("p", "This section applies the representations and classifiers from the course to our task. The central model is n-gram "
         "representations with multinomial naive Bayes, compared with other classical methods in Section 5.3. Morphological "
         "analysis used Okt, and stop words were not removed, because particles, endings and connectives reveal style rather "
         "than content and are therefore useful for separating AI from human text. The representation units are morpheme "
         "1–2-grams, word 1–2-grams and character 2–4-grams, each turned into BOW (presence), BOW (counts) and TF-IDF, giving "
         "nine combinations (minimum document frequency 2). The classifier is fixed to multinomial naive Bayes (α = 1). For "
         "long inputs the naive Bayes posterior saturates at 0 or 1 and cannot rank lines, so the score is "
         "log P(AI|x) − log P(human|x).")
add("p", "The TF-IDF weight and naive Bayes classifier are given below. Naive Bayes assumes that all features are "
         "independent, and Laplace (add-1) smoothing keeps the probability of features unseen in training from becoming 0 (α = 1).")
add("eq", "TF-IDF(w) = tf(w) × log( N / df(w) )")
add("eq", "P(C_i | x_1, …, x_n) = P(x_1 | C_i) · … · P(x_n | C_i) · P(C_i) / P(x_1, …, x_n)")
add("eq", "P̂(w_i | c_j) = ( count(w_i, c_j) + 1 ) / ( Σ_{w∈V} count(w, c_j) + |V| )")
add("eq", "s(x) = log P(AI | x) − log P(human | x)")
add("h2", "5.2 Feature selection")
add("p", "Using the 2×2 contingency-table formulas from the course, we computed DF, information gain (IG) and χ² for each "
         "feature on train data only, kept the top k features by value, and retrained the same naive Bayes. We compared k = "
         "500, 2,000, 5,000, 20,000 and all features.")
add("p", "DF is the number of lines in which feature w appears. IG is the reduction in class (AI, human) entropy from knowing "
         "whether w appears, and χ² is a statistic testing whether the appearance of w and the class are independent. w̄ "
         "denotes the absence of w, and N is the number of train lines.")
add("eq", "DF(w) = N_D(w)")
add("eq", "Entropy(absent w) = Σ_{C∈{AI, human}} −P(C) × log P(C)")
add("eq", "Entropy(given w) = P(w) [ Σ_C −P(C | w) log P(C | w) ] + P(w̄) [ Σ_C −P(C | w̄) log P(C | w̄) ]")
add("eq", "IG(w) = Entropy(absent w) − Entropy(given w)")
add("eq", "χ²(w) = N × [ P(AI, w) P(human, w̄) − P(human, w) P(AI, w̄) ]² / ( P(w) P(w̄) P(AI) P(human) )")
add("h2", "5.3 Compared methods")
add("p", "Alongside the naive Bayes model, we compared other classical methods from the course under the same data and "
         "evaluation rules. They fall into three families. The first uses the surface form of the line: character 2–4-gram "
         "TF-IDF and morpheme n-grams, each with logistic regression. The second uses stylistic features: part-of-speech "
         "ratios, part-of-speech bigram ratios, comma, quotation-mark and digit ratios and lexical diversity (TTR) computed "
         "from the morphological analysis, together with their difference from the mean of the other lines in the same article, "
         "classified with logistic regression. The third is probabilistic: morpheme 3-gram language models (Kneser–Ney) trained "
         "separately on human and AI train lines, scored by their log-probability ratio. We also compared a morpheme bigram "
         "language model (add-1) trained on human articles only and the perplexity of KoGPT2 used without training. Perplexity "
         "relies on the assumption that a language model predicts AI-written sentences more easily, giving lower values.")
add("h2", "5.4 Results")
add("p", "Table D compares the nine representations. Character 2–4-gram BOW (presence) was best with AUROC 0.686. TF-IDF "
         "reached 0.62–0.66 in ranking, but with the default naive Bayes decision (log ratio > 0) it labelled almost no line "
         "as AI (F1 0.001–0.042). On short lines the TF-IDF weights are small, so the decision leans towards the prior.")
add("cap", "Table D. Representation and unit (validation AUROC, naive Bayes)")
add("table", [2900, 1900, 1900, 1900], [["Unit", "BOW (presence)", "BOW (counts)", "TF-IDF"],
    ["Morpheme 1–2-gram", "0.677", "0.671", "0.645"], ["Word 1–2-gram", "0.672", "0.670", "0.664"],
    ["Character 2–4-gram", "0.686", "0.681", "0.616"]])
add("p", "Table E adds feature selection on top of character 2–4-gram BOW. Reducing the features from 1.06 million to "
         "20,000 actually raised AUROC from 0.686 to 0.716. IG and χ² gave almost the same results, while selecting by plain "
         "frequency (DF) was 0.01–0.06 lower at the same k. Rare n-grams act as noise, and keeping only features whose rates "
         "differ between AI and human lines works better for short inputs such as lines.")
add("cap", "Table E. Feature selection (validation AUROC, character 2–4-gram BOW + naive Bayes)")
add("table", [1500, 1400, 1400, 1400, 1400, 1700], [["Score", "k=500", "k=2,000", "k=5,000", "k=20,000", "all (1,068,810)"],
    ["DF", "0.624", "0.658", "0.679", "0.706", "0.686"], ["IG", "0.681", "0.701", "0.712", "0.716", "0.686"],
    ["χ²", "0.679", "0.701", "0.711", "0.716", "0.686"]])
add("p", "The final setting (character 2–4-gram BOW, top 20,000 features by IG, naive Bayes) reached test AUROC 0.713 and "
         "AI-line F1 0.551. Table F lists it with the other classical methods. TF-IDF with logistic regression, morpheme "
         "n-grams with logistic regression and stylistic features, all of which use the surface of a single line, gathered at "
         "almost the same level: test AUROC 0.709–0.730 and F1 0.543–0.559. The perplexity family, in contrast, was around "
         "0.6 or below random (0.5).")
add("cap", "Table F. Classical methods")
add("table", [3200, 1350, 1350, 1350, 1350], [["Method", "AUROC val", "AUROC test", "F1 val", "F1 test"],
    ["Char n-gram TF-IDF + logistic regression", "0.723", "0.730", "0.556", "0.559"],
    ["Char n-gram + IG + naive Bayes", "0.716", "0.713", "0.553", "0.551"],
    ["Stylistic features + logistic regression", "0.680", "0.722", "0.527", "0.551"],
    ["Morpheme n-gram + logistic regression", "0.706", "0.709", "0.544", "0.543"],
    ["n-gram LM log ratio", "0.663", "0.654", "0.514", "0.506"],
    ["KoGPT2 perplexity", "0.548", "0.587", "0.480", "0.481"],
    ["Bigram perplexity", "0.463", "0.458", "0.478", "0.479"]])
add("h2", "5.5 Performance by type")
add("p", "Table G splits the test results of the final setting by type. Fully rewritten articles reached F1 0.792, but "
         "articles with only three rewritten lines were much lower at 0.376–0.471. end was the hardest (F1 0.376, recall 0.564). "
         "The method also labelled 32.8% of the lines in human source articles as AI. This is because the threshold that "
         "maximises F1 is set low, towards recall; in practice the threshold should be re-chosen to reduce false positives.")
add("cap", "Table G. Test results by type (char 2–4-gram BOW + IG 20,000 + naive Bayes)")
add("table", [1900, 2200, 2300, 2200], [["Type", "AI-line F1", "AI-line recall", "Human-line FP"],
    ["full", "0.792", "0.656", "n/a"], ["front", "0.471", "0.704", "0.310"], ["middle", "0.443", "0.677", "0.338"],
    ["end", "0.376", "0.564", "0.343"], ["human", "n/a", "n/a", "0.328"]])
add("p", "Even when labelling lines one by one without using the structure that three consecutive lines change "
         "(validation), the share of partially rewritten articles in which at least one AI line was found was 96.7% for front, "
         "95.3% for middle and 87.3% for end. The share of articles whose highest-scoring line was a real AI line was 63% for "
         "front and middle and 52% for end, nearly three times the roughly 21% of picking a line at random. Classical methods "
         "therefore point to the suspicious part of an article quite well but are weak at drawing the exact boundary of the lines.")
add("h2", "5.6 Expressions that separate AI lines from human lines")
add("p", "We computed χ² of morpheme 1-grams on train lines and examined morphemes whose rates differ most between AI and "
         "human lines (Table H). AI-rewritten lines contained more expressions that link sentences smoothly or add formality, "
         "such as 여러 (‘several’), 가운데 (‘amid’), 한층 (‘further’), 아울러 (‘in addition’), 새로 (‘newly’) and 마련 "
         "(‘arrange’). Among character n-grams, joining clauses with a comma after ‘~며,’ appeared in 5.8% of AI lines and 2.2% "
         "of human lines and was the strongest signal. Human lines contained more expressions of reporters’ style that add "
         "facts or state sources, such as 또 (‘also’), 특히 (‘in particular’), 통해 (‘through’), 따르면 (‘according to’) and "
         "에선 (‘in’).")
add("cap", "Table H. Morphemes separating AI and human lines (share of train lines)")
add("table", [1500, 1100, 1300, 1500, 1100, 1300], [["More in AI lines", "AI", "Human", "More in human lines", "AI", "Human"],
    ["여러", "1.6%", "0.4%", "또", "0.7%", "2.2%"], ["가운데", "3.0%", "1.3%", "특히", "0.9%", "2.0%"],
    ["한층", "0.7%", "0.1%", "통해", "2.3%", "4.1%"], ["아울러", "1.1%", "0.4%", "따르면", "1.5%", "2.3%"],
    ["새로", "0.7%", "0.2%", "에선", "0.1%", "0.4%"], ["마련", "2.7%", "1.6%", "경우", "1.4%", "2.5%"]])
add("p", "These results show that the LLM keeps the content of the source while merging sentences and adding connectives. "
         "But these expressions are also used by human reporters, so the rate differences are only a few percentage points. A "
         "single word is not enough to decide, and even combining many signals, information from a single line does not go "
         "beyond AUROC 0.71–0.73.")
add("h2", "5.7 Summary")
add("p", "Applying the classical techniques from the course to this task gives three findings. First, character 2–4-grams "
         "are better than morphemes or words, and BOW suits naive Bayes better than TF-IDF. Second, reducing the features to "
         "about 20,000 with IG or χ² raises AUROC by 0.03. Third, methods that use the surface of a single line stop at test "
         "AUROC 0.71–0.73 and F1 around 0.55 regardless of the method. Going beyond this limit requires a model that reads "
         "the meaning of sentences together with the surrounding context, which Section 6 addresses with pretrained encoders.")

# ------------------------------------------------------------------ 6
add("h1", "6. Pretrained Encoders and Context Input")
add("h2", "6.1 Training-free methods (zero-shot)")
add("p", "We first checked whether AI lines can be found from language-model probabilities alone, without training. We "
         "computed per-line perplexity with Qwen2.5-1.5B and also the Binoculars score, the perplexity ratio of Qwen2.5-1.5B "
         "and its Instruct model. Inputs were either the line alone or the line with the preceding context. All four "
         "combinations gave test AUROC 0.49–0.53, at chance. Comparing mean scores of full and human articles at article level "
         "instead of line level still gave AUROC 0.44–0.53. This matches the KoGPT2 perplexity result in Section 5 (0.587). "
         "Fact-preserving rewriting barely changes the probabilities a language model assigns, so this task needs a trained "
         "classifier.")
add("h2", "6.2 Models and input")
add("p", "We compared three pretrained models: the Korean encoders KoELECTRA-small and KLUE-RoBERTa-base, and the Korean "
         "decoder LLM Kanana-2 1.3B. Kanana was fine-tuned for one epoch with LoRA (r = 16, α = 32, all linear layers, 18.7 "
         "million trainable parameters). There are two input modes. **Line input:** the target line (with neighbouring context "
         "lines attached with a separator token when needed) is classified as a binary decision. **Article input:** the lines of "
         "the article are joined with separator tokens into a 512-token window, token representations are averaged per line, "
         "and a linear layer outputs the score. Long articles are fed as windows overlapping by half, and lines spanning "
         "several windows get the mean score.")
add("p", "KLUE-RoBERTa-base was trained for 3 epochs with learning rate 3e-5 and batch size 8. AI lines identical to the "
         "source were excluded from the training loss only. Training ran on two Kaggle T4 GPUs.")
add("h2", "6.3 Results")
add("p", "Table I shows results by model and input mode.")
add("cap", "Table I. Pretrained models (test, trained on the original train set D0)")
add("table", [4200, 2200, 2200], [["Model", "Line input F1", "Article input F1"],
    ["KoELECTRA-small (14M)", "0.662", "0.810"], ["Kanana-2 1.3B + LoRA", "0.669", "0.800"],
    ["KLUE-RoBERTa-base (110M)", "0.682", "**0.861**"]])
add("p", "All three models improved greatly from line input to article input. Table J and Figure 2 show the results of "
         "widening the input step by step with the best model, KLUE-RoBERTa.")
add("cap", "Table J. Input range (KLUE-RoBERTa-base, test)")
add("table", [3500, 1600, 1500, 2000], [["Input", "F1", "AUROC", "Human-article FP"],
    ["Best classical (char n-gram TF-IDF + LR)", "0.559", "0.730", "—"], ["Target line only", "0.682", "0.851", "18.2%"],
    ["2 previous lines + target", "0.763", "0.914", "11.5%"], ["±1 line", "0.794", "0.932", "8.6%"],
    ["±2 lines", "0.824", "0.946", "7.1%"], ["Whole article (3 seeds)", "**0.861 ± 0.005**", "**0.961**", "**6.5%**"]])
add("fig", "encoder_context_bars", "Figure 2. Changing one thing at a time: the model (Step 3) and how much of the article it reads (Step 4). Test AI-line F1; squares show the model input (dark = target line).", 1.0)
add("p", "Even on the same single line, the encoder was 0.123 higher than the best classical method. Widening the input to "
         "the whole article added another 0.179 and reduced the share of human-article lines wrongly labelled AI from 18.2% "
         "to 6.5%. Input with only the preceding context, as in commercial detectors (2 previous lines), gave 0.763, lower "
         "than ±1 line (0.794) with the same number of context lines. Preceding context alone is not enough; the following "
         "context is also used. We interpret Kanana’s lower article-input score than the encoders, despite its larger size, as "
         "a result of being a decoder in which each line sees only preceding context. Combining the line-input and "
         "article-input scores with line length and position in a logistic regression gave 0.863, the same as the article "
         "model, meaning the article model already contains the information of the line model.")

# ------------------------------------------------------------------ 7
add("h1", "7. Why Context Helps: Layout-Controlled Experiments")
add("p", "Partial rewrites change three consecutive lines and full rewrites change every line, so a context model can learn "
         "the layout that “AI lines are adjacent”. Using KLUE-RoBERTa as the reference, this section examines in turn where "
         "the context gain comes from, how it changes with training data and generators, and which linguistic cues the model "
         "uses, and then improves the model based on the results.")
add("h2", "7.1 Layout-controlled test")
add("p", "We call the original split T1 and built a separate control set T2 that changes only the layout. T2 takes full "
         "articles from validation and test that can be aligned line by line with the source (character similarity of at "
         "least 0.3 for every line) and inserts AI lines into the source in four layouts: 3 contiguous lines, 3 scattered "
         "lines (at least 2 human lines between them), 1 line and 5 contiguous lines. AI lines avoid the first and last lines. "
         "The same article appears in all four layouts, giving paired comparisons (228 test articles). The threshold chosen on "
         "T1 validation is used unchanged.")
add("cap", "Table K. F1 by layout (T2 test)")
add("table", [3000, 2000, 2000, 1600], [["Model", "Contiguous 3", "Scattered 3", "Drop"],
    ["Target line only", "0.617", "0.609", "−0.008"], ["±1 line", "0.645", "0.361", "−0.283"],
    ["±2 lines", "0.586", "0.299", "−0.286"], ["Whole article (3 seeds)", "0.592", "0.340", "−0.251"],
    ["Target line only + HMM", "0.615", "0.344", "−0.271"]])
add("p", "The line-only model barely changed when the layout changed, but every context model dropped by more than 0.25. To "
         "find the cause we added an HMM as a reference. The HMM takes the line model’s scores as observations with two states, "
         "human and AI; transition probabilities are counted from train labels, and temperature and threshold are chosen on "
         "validation. It is post-processing that does not read the content of neighbouring lines and only adds the rule that "
         "“a line is likely to have the same label as its neighbours”. Even so, it raised T1 F1 from 0.682 to 0.831, the level "
         "of the context models, and dropped like the context models on the scattered layout (−0.271). Much of the context "
         "gain therefore comes from the layout rather than from linguistic signals in the lines. Still, the whole-article model "
         "is higher than the HMM (0.861 vs 0.831) with fewer false positives, so part of the gain comes from reading the content.")
add("h2", "7.2 Layout augmentation")
add("p", "To reduce the dependence on layout, we built augmented data from train articles only. D0 is the original train "
         "set (7,000 articles). D1 (+2,246 articles) inserts 1–5 AI lines into source articles, contiguously or apart. D2 "
         "(+6,629 articles) adds 4,383 articles built the same way and 2,246 full articles with 1–4 lines reverted to the source.")
add("cap", "Table L. Results by training data (KLUE-RoBERTa-base article model, test)")
add("table", [2100, 1300, 1500, 1400, 1400, 1400], [["Training data", "T1 F1", "Middle-line F1", "Contiguous 3", "Scattered 3", "Human FP"],
    ["D0 (3 seeds)", "0.861", "0.637", "0.592", "0.340", "6.5%"], ["D1", "0.860", "0.663", "0.640", "0.471", "5.8%"],
    ["D2 (2 seeds)", "0.825", "0.674", "0.669", "0.537", "8.1%"]])
add("p", "D1 kept T1 performance while raising the scattered layout from 0.340 to 0.471. D2 raised it to 0.537 but lost "
         "0.036 on T1 and increased false positives. The more augmentation, the larger both the gain and the loss. The "
         "scattered layout is still below the line-only model (0.609), so the dependence on layout decreased but did not "
         "disappear. KoELECTRA and Kanana showed the same trend: training on D1 raised the scattered layout from 0.307 to "
         "0.402 and from 0.376 to 0.464, respectively. The line-input model stayed the same when trained on D2 (0.682 → "
         "0.684), as expected for a model that does not see the layout.")
add("h2", "7.3 Unseen generator providers")
add("p", "We removed one provider’s AI articles from train (keeping the human articles), trained, and evaluated only on that "
         "provider’s test articles. The threshold was also chosen on validation without that provider. F1 dropped for GPT "
         "from 0.875 to 0.688 (−0.186), for Claude from 0.876 to 0.803 (−0.073) and for Gemini from 0.880 to 0.720 (−0.160) "
         "(Figure 3). On the remaining providers it stayed at 0.854–0.874, so the detector partly memorises provider-specific "
         "style. GPT is 56% of the AI articles, so removing it also shrinks the training data a lot and the causes are mixed. "
         "Gemini, in contrast, dropped sharply even though only 12% of the data was removed.")
add("fig", "holdout_bars", "Figure 3. F1 on one provider’s test articles when that provider is seen in training or held out. Thresholds are chosen on validation without the held-out provider.", 0.47)
add("h2", "7.4 Expressions that give AI lines away")
add("p", "We compared 21,513 lines of human articles and 20,575 lines of full articles in train (excluding lines identical to "
         "the source). Both sets cover every line position in the article, so position effects such as first lines or "
         "quotation lines are not mixed in. For each word we computed the log-odds z-score of Monroe et al. (2008) (informative "
         "Dirichlet prior, α₀ = 1000, words seen at least 30 times) and counted occurrences per 1,000 lines.")
add("cap", "Table M. Occurrences per 1,000 lines (train, human vs full)")
add("table", [1700, 2900, 1200, 1200, 1600], [["Group", "Expression", "Human", "AI", "Ratio"],
    ["Source", "관계자 (an official)", "27.9", "15.7", "human 1.8×"], ["Source", "따르면 (according to)", "24.1", "15.1", "human 1.6×"],
    ["Source", "ends in 말했다/밝혔다 etc. (said)", "109.1", "76.3", "human 1.4×"],
    ["Retelling", "여러 (several)", "4.6", "18.1", "AI 3.9×"], ["Retelling", "뒤 (after)", "8.3", "28.2", "AI 3.4×"],
    ["Retelling", "가운데 (amid)", "12.8", "28.5", "AI 2.2×"], ["Fact", "lines with a number", "510.5", "509.4", "same"]])
add("p", "The AI keeps numbers, that is the facts, and changes how the facts are told. Expressions that state sources are "
         "1.4–1.8 times rarer, and words that link events (뒤, 가운데) and words that lump things together (여러) are 2.2–3.9 "
         "times more frequent. Provider-specific habits are also clear. Gemini starts lines with 아울러 (‘in addition’) at 43.3 "
         "per 1,000 lines, 12 times the human rate (3.5) (Figure 4), which fits the large drop when Gemini was held out in "
         "Section 7.3. This interpretation is a tendency read from frequency differences and was not checked by comparing "
         "lines with the source one by one.")
add("fig", "lang_connectives", "Figure 4. Lines starting with 아울러 (‘in addition’), per 1,000 lines, by generator (train).", 0.47)
add("h2", "7.5 Are the cues enough?")
add("p", "We checked how useful the cues are in two directions. **A model with cues only:** we built hand-made features from "
         "marker words, sentence endings, line-initial connectives, length, punctuation, position and article-level word "
         "balance and trained logistic regression. Adding feature groups one at a time by validation AUROC, article-level word "
         "balance was selected first. But even with all groups, test F1 was only 0.559, the same level as the best classical "
         "method. **Removing cues from a trained model:** we kept the KLUE-RoBERTa-large article model (D1, linear head) "
         "fixed, changed only the test text and scored it again. Marker words were chosen on train only.")
add("cap", "Table N. Input-removal test (KLUE-RoBERTa-large, test)")
add("table", [3500, 1700, 1300, 1700], [["Change to the test text", "Lines changed", "F1", "Middle-line F1"],
    ["Original test", "—", "0.875", "0.716"], ["Line-initial connectives removed", "11%", "0.872", "0.709"],
    ["20 AI-side marker words removed", "17%", "0.834", "0.654"], ["20 human-side marker words removed", "38%", "0.856", "0.705"],
    ["All 40 marker words removed", "49%", "0.804", "0.644"], ["Punctuation removed", "56%", "0.817", "0.654"],
    ["Line order shuffled", "100%", "0.802", "0.548"]])
add("p", "AI-side words lowered performance more than human-side words even though they changed fewer lines. Connectives had "
         "almost no effect. With all marker words removed, F1 stayed at 0.80, so the model looks at a broader style than the "
         "word list. Shuffling line order lowered middle-line F1 the most, from 0.716 to 0.548, confirming in this model the "
         "layout dependence of Section 7.1. The marker words were chosen by log-odds only and therefore include function words "
         "such as 이, 그 and 등.")
add("h2", "7.6 Analysis-driven model improvement and the final model")
add("p", "The analyses above revealed the remaining weakness. Splitting AI lines by character similarity to the original "
         "line, even lines very different from the source (similarity below 0.5) were recalled at only 0.75 in middle articles "
         "but at 0.95 in full articles. Lines almost identical to the source (0.95 or above) were only 4% of middle AI lines. "
         "Lines are missed more often because they sit between human lines than because they resemble the source. Also, the "
         "relation between lines was added only after training, through the HMM.")
add("p", "We therefore changed the output layer of the article model, keeping the encoder, data (D1) and evaluation rules. "
         "Each line representation is concatenated with “that line − the window mean” so that lines different from their "
         "surroundings stand out, and a one-layer bidirectional LSTM (256 × 2) on top of the line representations learns the "
         "relations of line order together with the encoder (the new head). The head’s learning rate is 1e-3, and the "
         "encoder’s is 3e-5 for base and 1e-5 for large (batch 4).")
add("cap", "Table O. Effect of the new head (same encoder, D1, test; Middle = middle-line F1)")
add("table", [1750, 1700, 1150, 1250, 1400, 1150], [["Setting", "T1 F1", "Middle", "Human FP", "Scattered", "+HMM"],
    ["base, linear (1 seed)", "0.860", "0.663", "5.8%", "0.471", "0.872"],
    ["base, new (2 seeds)", "0.872 ± 0.002", "0.711", "6.1%", "0.452", "0.881"],
    ["large, linear (3 seeds)", "0.860 ± 0.025", "0.671", "5.7%", "0.449", "0.870"],
    ["large, new (2 seeds)", "**0.887 ± 0.001**", "**0.743**", "**4.7%**", "**0.512**", "**0.903**"]])
add("p", "The new head raised middle-line F1, the weakness it targeted, by 0.048 for base and 0.072 for large (Figure 5). The "
         "large linear head swung between 0.825 and 0.879 across seeds, while the new head was stable at 0.886 and 0.888. "
         "Even with a layer that learns line order, the scattered layout actually rose from 0.449 to 0.512.")
add("fig", "head_effect_bars", "Figure 5. Linear head vs new head (contrast + BiLSTM) with the same encoder and data (D1), on all test lines and on middle articles (AI lines hidden mid-article). Seed means.", 1.0)
add("p", "The final model is an ensemble that averages the scores (log-odds) of article models, followed by the HMM. Members "
         "were chosen from the six models trained in the new-head experiment, adding one at a time to maximise validation F1. "
         "Four models were selected: two seeds of large with the new head, one base with the new head and one large with the "
         "linear head. The final model reaches test F1 0.910 (0.894 for the ensemble alone), AUROC 0.978 and a human-article "
         "false-positive rate of 2.7% (Figure 6). Middle-line F1 is 0.755 with the ensemble alone. The HMM gives the best "
         "performance on contiguous edits but lowers the scattered layout from 0.512 to 0.253. We therefore report both the "
         "setting that assumes contiguous edits (ensemble + HMM) and the setting that assumes no layout (ensemble only).")
add("fig", "final_steps_bars", "Figure 6. Test AI-line F1 from the best classical method to the final model (ensemble of four article models + HMM).", 1.0)

# ------------------------------------------------------------------ 8
add("h1", "8. Conclusion and Future Work")
add("p", "We built a dataset (10,000 articles) in which an LLM rewrote some lines of human-written Korean news while keeping "
         "the facts, and studied line-level detection of which lines were rewritten. The n-gram representations and feature "
         "selection from the course stopped at AUROC 0.71–0.73 and F1 0.56 with the surface of a single line. The perplexity "
         "family and training-free LLM scores were close to random. A pretrained encoder reading the whole article reached F1 0.86.")
add("p", "The analyses established three facts. First, much of the context gain comes from the layout, that AI lines are "
         "adjacent, rather than from the content of the lines. When the same AI lines are scattered, context models drop by "
         "more than 0.25, and an HMM rule that does not read the content shows the same gain and loss. Augmentation with "
         "varied layouts reduces this dependence but partly trades off the original performance. Second, the detector partly "
         "memorises provider-specific style and drops by 0.07–0.19 on providers unseen in training. Third, the AI keeps the "
         "facts while using fewer source attributions and more words that link events. These cues alone reach only F1 0.56, "
         "and the trained model keeps 0.80 when they are removed, so it looks at a broader style than the word list.")
add("p", "Changing the output layer to target the weakness found in this analysis, AI lines hidden between human lines, "
         "raised middle-line F1 from 0.67 to 0.74. The final ensemble reached F1 0.910 with a human-article false-positive "
         "rate of 2.7%, exceeding both initial goals: a human-article false-positive rate of 5% or less and a middle-line F1 "
         "of 0.70 or more.")
add("p", "**Limitations.** The data are synthetic, built with one rewriting instruction and six generators, and include AI "
         "lines identical to the source (1,862 lines). The results therefore cannot be generalised to natural co-writing or to "
         "other generators. Performance still drops sharply on scattered edits and unseen providers. Also, the ensemble and HMM "
         "settings were all chosen on validation, so they need to be checked again on separate data.")
add("p", "**Future work.** We will add more generator providers to training to test generalisation to unseen models, and "
         "compare the amount and design of layout augmentation systematically. A model that reads the whole article at once "
         "instead of windows could further improve middle-line detection. Finally, validation on articles that real reporters "
         "polished with an LLM would show the gap between synthetic and real data.")

# ------------------------------------------------------------------ refs
add("h1", "References")
add("ref", "[1] AI-Hub. Document Summarization Text (문서요약 텍스트). https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=97")
add("ref", "[2] DSAIL-SKKU. LEDE official repository. https://github.com/DSAIL-SKKU/LEDE")
add("ref", "[3] Zhang, Q. et al. (2024). LLM-as-a-Coauthor: Can Mixed Human-Written and Machine-Generated Text Be Detected? Findings of NAACL, 409–436. https://aclanthology.org/2024.findings-naacl.29/")
add("ref", "[4] Wang, P. et al. (2023). SeqXGPT: Sentence-Level AI-Generated Text Detection. Proceedings of EMNLP 2023.")
