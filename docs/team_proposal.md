# Korean News Authorship Detection and Probability Estimation

Team9 Moon Seong-Min, Park Se-Yong, Lim Jae-Min, Choi Min-Seo

## 1. Purpose of the Project

This semester, we plan to develop NLP model that classifies new Korean news articles as human-written or AI-generated and reports a calibrated probability of AI authorship. AI articles from LEDE and human articles will be jointly used to train one binary classifier. We will compare our models with existing detectors on the same articles and examine performance across news categories and generators.

## 2. Motivation

Fluent AI-generated articles make authorship difficult to infer from text alone. High detector accuracy on familiar data may not be transferred to new generators or writing conditions. The previous study (Raid) reports weaknesses under unseen generators and changes in generation settings. We will examine these issues in Korean news through controlled data construction, measuring human false positives and probability reliability alongside classification performance.

## 3. Background Information

### (1) News Authorship Detection

This task distinguishes human writing from AI generation, rather than determining factual accuracy. AI may write factual news, and humans may write false news. We will consider various subjects to sufficient samples in each category.

### (2) LEDE and Probability Outputs

Both approaches accept article text: TF-IDF converts it into numerical features for logistic regression, while a BERT tokenizer converts it into token IDs for a pretrained contextual model. A classification head outputs class scores. LEDE supplies AI text and source IDs - human originals must be obtained separately. Predicted probabilities indicate class membership, not the proportion of words written by AI.

## 4. Hypothesis

H1. Pretrained Korean language model will achieve higher Macro-F1 than a TF-IDF and logistic regression baseline by using contextual representations.

H2. Adding measurable stylistic features to the TF-IDF baseline will improve classification performance on articles from unseen AI generators, compared with TF-IDF alone, under the same data splits and category and length controls.

H3. Calibration will lower the Brier score and improve probability reliability.

H4. Training with explicitly labeled hybrid articles will distinguish them better than treating uncertain binary predictions as hybrids. We will test each hypothesis experimentally.

## 5. Required Raw Data

- Human articles: newspaper source texts from the AI Hub Document Summarization Text dataset. Its description lists 300,000 newspaper originals with IDs and publication metadata.

- AI articles: ai_article, human_rid, model, strategy and category from LEDE Korean CSV files. Our initial target is 5,000 human and 5,000 AI articles.

- Comparison data: existing detector scores for the same articles. An extension will use AI-edited human articles with recorded changes.

## 6. Required Data Processing

### (1) Labels and Source Matching

We will assign human=0 and AI=1 and verify LEDE human_rid matches against AI Hub id. We will use originals, inspect captions and automated-writing notices, and retain metadata only for evaluation. For the extension, hybrid=2 will be assigned from recorded human/AI workflows. We will define qualifying edits before labeling; low model confidence alone will not establish hybrid authorship.

### (2) Preprocessing and Data Splits

We will consistently remove bylines, emails, copyright notices and markup from both classes while preserving spacing and punctuation. We will balance category and length distributions and remove exact and near duplicates. To match the 500-word segment format of the LEDE data used in this project, human-written articles will also be divided into segments of up to 500 words using the same word-counting convention. Shorter articles and final segments will be retained at their original lengths. Each original and all AI derivatives, and similar reports of the same event where feasible, will form one group. Target group split ratios are 70% training, 15% validation and 15% testing.

### (3) Feature Extraction

We will extract word/character n-gram TF-IDF, sentence-length statistics, lexical diversity, repetition, punctuation and ending patterns. Vocabulary, IDF and normalization will be fitted only on training data. BERT will learn contextual representations through fine-tuning. Long-article segments will remain in the same source group.

## 7. Training and Evaluation

1. We will compare TF-IDF with logistic regression, its stylistic-feature extension, and a Korean BERT-family classifier. Models will classify each segment, and segment scores will be averaged for articles with multiple segments before article-level probability calibration. Fast-DetectGPT will be evaluated first. Then we will train a three-class human/AI/hybrid model with a softmax classification head, if labeled hybrid data are sufficient.

2. Binary metrics will include Macro-F1, AUROC, AI recall and human false-positive rate. Three-class evaluation will report Macro-F1, hybrid precision/recall/F1 and a confusion matrix. We will analyze categories and strategies, and exclude a generator from training and validation to test its outputs from new source groups. Binary detectors will be compared on the binary test set; hybrid results will be reported separately.

3. Validation data will be divided for model selection and calibration. We will consider sigmoid scaling for binary scores and temperature scaling for neural logits. Thresholds and an abstention interval will be selected on validation data. Reliability plots, binary or multiclass Brier scores, and the fraction of inputs receiving a decision will be reported.

## 8. Considerations and Expected Limitations

- Publication by a news outlet does not certify exclusively human authorship. We will document label assumptions and possible contamination, follow AI Hub terms and respect LEDE CC BY-NC 4.0.

- Performance and probability reliability may change with new domains, generators or real-world AI prevalence. Content changes introduced by generation strategies may also affect results.

- A hybrid probability is not an AI-written percentage, and a 50/50 binary output does not imply hybrid writing. Hybrid detection needs explicit labels and may fail on unfamiliar collaboration workflows. Authorship detection does not verify factual accuracy.

## 9. Expected Contribution

We will deliver a reproducible Korean news comparison of lexical, stylistic and contextual models, including detector limitations, human false positives and probability reliability. Outputs include code, category/generator results, calibration analysis and an article-input demo - hybrid classification is an extension.
