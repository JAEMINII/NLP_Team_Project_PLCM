# Which Lines Did the LLM Rewrite? Line-Level Detection of AI Rewriting in Korean News Articles

Team 9 (PLCM): Seongmin Moon, Seyong Park, Jaemin Lim, Minseo Choi · Unstructured Data Analysis, Hanyang University, Fall 2026

When an LLM rewrites some lines of a human-written Korean news article while keeping the facts, can we find which lines were rewritten? We built the PLCM v8 dataset (10,000 articles, 153,487 lines, six generators from three providers) and compared classical text-analysis methods, training-free language-model scores and pretrained encoders on this line-level task.

## Final submission

- [Final report (PDF)](final/Unstructured_Analysis_Team9_Final_Report.pdf)
- [Presentation slides (PDF)](final/NLP_final_presentation_Team9.pdf)

## Main results (test, AI-line F1)

| Method | F1 | Notes |
|---|---|---|
| Best classical method (character 2–4-gram TF-IDF + logistic regression) | 0.559 | AUROC 0.730 |
| Training-free LLM scores (Qwen2.5-1.5B perplexity, Binoculars) | — | AUROC 0.49–0.53 |
| KLUE-RoBERTa-base, target line only | 0.682 | |
| KLUE-RoBERTa-base, whole article (3 seeds) | 0.861 ± 0.005 | |
| KLUE-RoBERTa-large, new head (2 seeds) | 0.887 ± 0.001 | middle-line F1 0.743 |
| Final ensemble | 0.894 | middle-line F1 0.755, scattered layout 0.512 |
| Final ensemble + HMM | **0.910** | AUROC 0.978, human-article false-positive rate 2.7%, scattered layout 0.253 |

All thresholds were chosen on validation and applied unchanged to test. Test was not used to select models or settings.

## Repository layout

| Path | Contents |
|---|---|
| `final/` | Final report and presentation slides (PDF) |
| `experiments/` | Code and results behind the report, one folder per member |
| `other_experiments/` | Exploratory runs and earlier versions not used in the report ([index](other_experiments/README.md)) |
| `docs/Dataset.md` | Data collection, preprocessing, generation and quality control (Korean) |
| `docs/Protocol.md` | Second-round experiment and evaluation rules: layout-controlled set T2, augmented data D1 and D2, shared metrics (Korean) |
| `docs/Experiments.md` | First-round results of every member (interim record, Korean) |
| `docs/figures/` | Slide and report figures with the code that draws them (`make_dataset_figures.py`, `make_results_figures.py`) |
| `docs/team_proposal.*` | Initial proposal (document-level detection) |
| `docs/report_en/` | English report draft and its builder (`python make_report.py`); the final version is the PDF in `final/` |

The data CSVs contain AI-Hub article text and are not in this repository because AI-Hub does not allow redistribution; the team shares them on [Google Drive](https://drive.google.com/drive/folders/1SoxMtWy9KBAVrUR7IgLFanO5ptqPDx7B?hl=ko). The repository holds only per-line scores (`*_scores.npy`, in CSV line order), metrics (`metrics.json`) and summary tables.

## Report sections, code and results

| Report | Contents | Code | Results |
|---|---|---|---|
| 1.1 | Document-level detection (AI-Hub vs LEDE, AUROC per strategy, length-only baseline) | `experiments/document_level/` (`prepare_lede_aihub.py`, `demo_strategy_baseline.py`, `run_ib_ngram.py`) | `experiments/document_level/data_processed/` |
| 1.1 | 16 stylistic features after format and length control (AUROC 0.80) | `experiments/minseo/초기 실험.py` | `experiments/minseo/초기 실험.md`, section 6 |
| 3 | Dataset construction | — | `docs/Dataset.md` |
| 4 | Evaluation rules and shared scorer (F1, AUROC, threshold, HMM) | `experiments/jaemin/evaluate_run.py` | `docs/Protocol.md` |
| 5.1–5.2, 5.4–5.5 | Representation and unit comparison, DF/IG/χ² feature selection, naive Bayes (Tables D, E, G) | `experiments/seongmin/S_line_seongmin.ipynb`, `S_test_seongmin.py`, `00_preprocess.py` | `experiments/seongmin/결과요약_줄단위.md`, `results/`, `PLCM_runs/` |
| 5.5 | Line-by-line decisions without the 3-line structure | `experiments/seongmin/S_line_free.ipynb` | notebook output |
| 5.3 (Table F) | Stylistic features, n-gram LM log ratio, KoGPT2 perplexity | `experiments/minseo/03_style_features.py`, `05_ngram_lm.py`, `02_kogpt2_ppl.py` | `experiments/minseo/1,2차 실험 결과.md`, `results/1차/` |
| 5.3 (Table F) | Morpheme n-grams + logistic regression, bigram perplexity | `experiments/seyong/week12_transfer/`, `experiments/seyong/y1_y2_y3_v1/src/` | `experiments/seyong/protocol_regrade_20261126/` (re-scored with the shared scorer) |
| 5.6 | Morphemes separating AI and human lines (Table H) | `experiments/seongmin/S_line_seongmin.ipynb` | `experiments/seongmin/결과요약.md` |
| 6.1 | Training-free methods (Qwen2.5 perplexity, Binoculars) | `experiments/jaemin/zeroshot_scores.py` | `experiments/jaemin/runs_final/zeroshot_qwen2.5-1.5b_*` |
| 6.2–6.3 | KLUE-RoBERTa line input and input range (Table J) | `experiments/jaemin/klue_roberta_line_v2.py`, `final_experiments_kaggle.ipynb` | `experiments/jaemin/runs_final/klue-roberta_{line,prev2,ctx1,ctx2}_*` |
| 6.2–6.3 | KLUE-RoBERTa article input | `experiments/jaemin/klue_roberta_article.py` | `experiments/jaemin/runs_final/klue-roberta_article_*` |
| 6.2–6.3 | KoELECTRA-small, Kanana-2 1.3B + LoRA (Table I) | `experiments/minseo/08_final_protocol.py`, `09_collect_results.py` | `experiments/minseo/최종 실험 결과.md`, `results/3차/` |
| 6.3 | Fusion of line and article models | `experiments/jaemin/final_analysis.py fusion` | `experiments/jaemin/runs_final/fusion_line_article/` |
| 7.1 | Layout-controlled set T2 and HMM comparison (Table K) | `experiments/jaemin/build_layout_sets.py`, `evaluate_run.py` | `experiments/jaemin/runs_final/results/summary.md` |
| 7.2 | Layout augmentation D1 and D2 (Table L) | `experiments/jaemin/build_layout_sets.py` (D1), `build_train_d2.py` (D2) | `experiments/jaemin/runs_final/results/summary.md` |
| 7.3 | Unseen generator providers | `experiments/jaemin/final_analysis.py holdout` | `experiments/jaemin/runs_final/results/holdout.md` |
| 7.4 | Expressions that give AI lines away (Table M) | `experiments/jaemin/final_analysis.py language` | `experiments/jaemin/runs_final/results/language.md` |
| 7.5 | Cue-only model and input-removal test (Table N) | `experiments/jaemin/final_analysis.py feature_model`, `perturb_build`, `perturb_eval` | `experiments/jaemin/runs_final/results/features.md`, `results/large/perturb_s1.md` |
| 7.6 | Recall by similarity to the original line | `experiments/jaemin/final_analysis.py editdist` | `experiments/jaemin/runs_final/results/editdist.md` |
| 7.6 | New head (Table O) and large model | `experiments/jaemin/klue_roberta_article.py --head ctx`, `ctxhead_kaggle.ipynb`, `large_final_kaggle.ipynb` | `experiments/jaemin/runs_final/results/ctxhead/summary.md`, `results/large/summary.md` |
| 7.6 | Final ensemble | `experiments/jaemin/ensemble_select.py`, `ensemble_runs.py` | `experiments/jaemin/runs_final/ensemble_final/` |

The "character n-gram TF-IDF + logistic regression" row of Table F (Jaemin) comes from an early Colab run whose code is not in the repository; its numbers are recorded in `docs/Experiments.md`.

## Reproduction

1. Download `plcm_v8_{train,validation,test}.csv` and `layout/plcm_v8_layout_{validation,test}.csv` from the team drive into one folder (`DATA_DIR`).
2. Train a model and save its per-line scores in a run folder. Pretrained models were trained on two Kaggle T4 GPUs; the run order is in the notebooks (`experiments/jaemin/*_kaggle.ipynb`).
3. Compute the metrics with the shared scorer:
   ```
   python experiments/jaemin/evaluate_run.py RUN_DIR DATA_DIR
   ```
4. Build the summary tables with `python experiments/jaemin/final_analysis.py summary RUNS OUT`.

Required packages: numpy, scikit-learn, torch, transformers and konlpy (Okt, needs Java). Each member's folder has its own README with run details.

## Roles

| Member | Data generation | Experiments |
|---|---|---|
| Seongmin Moon | Gemini | Naive Bayes and feature selection (Section 5) |
| Seyong Park | GPT-6 Luna | Perplexity, logistic regression and embedding experiments (Section 5) |
| Jaemin Lim | GPT-6 Sol, Astra, Claude Opus | KLUE-RoBERTa, layout control and augmentation, analysis, new head and final model (Sections 6–7), evaluation rules |
| Minseo Choi | Claude Sonnet | Initial document-level experiments, stylistic features, KoGPT2 and n-gram LM (Section 5), KoELECTRA and Kanana (Section 6) |

## Branches

The members' branches (`jaemin`, `minseo`, `seongmin`, `seyong`) are kept as they were, and their state before the cleanup is tagged `pre-cleanup-*`.
