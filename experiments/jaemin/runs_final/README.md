# Final runs (Kaggle T4 x2, `final_experiments_kaggle.ipynb`)

Each folder holds per-line scores (`*_scores.npy`, CSV line order), `report.json`, `log.txt` and `metrics.json` from `evaluate_run.py` (threshold chosen on T1 validation; test is not used for any selection). Model weights are not stored. `results/` holds the tables written by `final_analysis.py`: `summary.md` (A, B, C, F, H), `holdout.md` (D), `language.md` (E).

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

## KLUE-RoBERTa-large (`large_final_kaggle.ipynb`, D1, lr 1e-5, batch 4)

| run | val F1 | T1 F1 | middle F1 | human FP | T2 contig3 | T2 scatter3 | val F1 +HMM | T1 F1 +HMM | FP +HMM |
|---|---|---|---|---|---|---|---|---|---|
| large s1 | 0.876 | 0.875 | 0.716 | 0.054 | 0.693 | 0.478 | **0.891** | **0.891** | 0.034 |
| large s2 | 0.807 | 0.825 | 0.573 | 0.054 | 0.553 | 0.369 | 0.812 | 0.826 | 0.054 |
| ensemble large s1+s2 | 0.872 | 0.878 | 0.693 | 0.044 | 0.663 | 0.453 | 0.883 | 0.884 | 0.029 |
| ensemble base6 + large s1 | 0.878 | 0.882 | 0.703 | 0.045 | 0.660 | 0.428 | 0.885 | 0.889 | 0.045 |
| ensemble base6 + large s1+s2 | 0.876 | 0.880 | 0.694 | 0.048 | 0.662 | 0.433 | 0.885 | 0.888 | 0.037 |
| ensemble base D1 + large s1+s2 | 0.873 | 0.878 | 0.688 | 0.039 | 0.679 | 0.463 | 0.886 | 0.887 | 0.032 |

The two large seeds differ by 0.05 (s2 trained less well; validation shows it). By validation F1, large s1 + HMM is the
best single configuration (T1 0.891); the 8-model ensemble + HMM (0.888) does not depend on one seed.
`results/large/perturb_s{1,2}.md`: input-removal test (experiment I) on each large model.

## Context-contrast + BiLSTM head (`--head ctx`, `ctxhead_kaggle.ipynb`, D1)

Same encoder, data and evaluation; only the output layer changes (line vs window mean, BiLSTM over lines).

| setting | T1 F1 | middle F1 | human FP | T2 scatter3 | T1 F1 +HMM |
|---|---|---|---|---|---|
| base, linear head (1 seed) | 0.860 | 0.663 | 0.058 | 0.471 | 0.872 |
| base, ctx head (2 seeds) | 0.872 ± 0.002 | 0.711 | 0.061 | 0.452 | 0.881 |
| large, linear head (3 seeds) | 0.860 ± 0.025 | 0.671 | 0.057 | 0.449 | 0.870 |
| large, ctx head (2 seeds) | **0.887 ± 0.001** | **0.743** | **0.047** | **0.512** | **0.903** |

## Final model (`ensemble_final`)

Chosen on T1 validation F1 with HMM (0.905): mean log-odds of large ctx s1, large ctx s2, base ctx s2 and large linear s3,
selected greedily among the ctxhead notebook's runs. T1 test F1 0.894 (raw), **0.910 with HMM**, AUROC 0.978,
middle F1 0.755 (raw), human FP 2.7% (HMM), T2 scatter3 0.512 (raw) / 0.253 (HMM).
Close alternatives: greedy over all 13 runs (`ensemble_selected_all`, validation 0.903 → test 0.907) and the two
large ctx models (`ensemble_large_ctx2`, 0.904 → 0.908).
