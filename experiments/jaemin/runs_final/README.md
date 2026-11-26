# Final runs (Kaggle T4 x2, `final_experiments_kaggle.ipynb`)

Each folder holds per-line scores (`*_scores.npy`, CSV line order), `report.json`, `log.txt` and `metrics.json` from `evaluate_run.py` (threshold chosen on T1 validation, test used once). Model weights are not stored. `results/` holds the tables written by `final_analysis.py`: `summary.md` (A, B, C, F, H), `holdout.md` (D), `language.md` (E).

Ensembles were added afterwards from the stored scores with `ensemble_runs.py` (mean log-odds, no weights, no training).

## Headline (T1 test line-level AI F1)

| run | T1 F1 | middle F1 | human-article FP | T2 contig3 | T2 scatter3 |
|---|---|---|---|---|---|
| line only, D0 | 0.682 | 0.614 | 0.182 | 0.617 | 0.609 |
| whole article, D0 (3 seeds) | 0.861 ± 0.005 | 0.637 | 0.065 | 0.592 | 0.340 |
| whole article, D1 | 0.860 | 0.663 | 0.058 | 0.640 | 0.471 |
| whole article, D2 (2 seeds) | 0.825 | 0.674 | 0.081 | 0.669 | 0.537 |
| ensemble of 6 article models | 0.876 | 0.688 | 0.052 | 0.646 | 0.430 |
| ensemble of 6 + HMM | 0.883 | 0.640 | 0.039 | 0.596 | 0.268 |

The ensemble + HMM has the best T1 validation F1 (0.878). The HMM imposes contiguous AI spans, so it lowers scattered-layout F1.

Zero-shot Qwen2.5-1.5B (perplexity, Binoculars) is at chance (AUROC 0.49-0.53). The Kanana-2 zero-shot run failed (`trust_remote_code=True` missing) and was not repeated.
