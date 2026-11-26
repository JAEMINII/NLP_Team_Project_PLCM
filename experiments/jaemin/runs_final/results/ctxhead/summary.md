## All runs (test)

| run | T1 F1 | AUROC | middle F1 | human FP | T2 contig3 | T2 scatter3 | HMM F1 |
|---|---|---|---|---|---|---|---|
| ensemble_selected | 0.894 | 0.978 | 0.755 | 0.049 | 0.715 | 0.512 | 0.910 |
| klue-roberta-large_article_D1_s3 | 0.879 | 0.972 | 0.725 | 0.064 | 0.697 | 0.498 | 0.893 |
| klue-roberta-large_ctxhead_D1_s1 | 0.886 | 0.972 | 0.742 | 0.047 | 0.703 | 0.516 | 0.904 |
| klue-roberta-large_ctxhead_D1_s2 | 0.888 | 0.974 | 0.744 | 0.047 | 0.708 | 0.509 | 0.903 |
| klue-roberta_ctxhead_D1_s1 | 0.874 | 0.968 | 0.703 | 0.062 | 0.703 | 0.448 | 0.879 |
| klue-roberta_ctxhead_D1_s2 | 0.870 | 0.967 | 0.719 | 0.061 | 0.683 | 0.457 | 0.883 |

## Per setting (seed mean ± sd)

| setting | seeds | T1 F1 | AUROC | middle F1 | human FP | T2 contig3 | T2 scatter3 | HMM F1 |
|---|---|---|---|---|---|---|---|---|
| ensemble_selected | 1 | 0.894 | 0.978 | 0.755 | 0.049 | 0.715 | 0.512 | 0.910 |
| klue-roberta-large_article_D1 | 1 | 0.879 | 0.972 | 0.725 | 0.064 | 0.697 | 0.498 | 0.893 |
| klue-roberta-large_ctxhead_D1 | 2 | 0.887 ± 0.001 | 0.973 ± 0.001 | 0.743 ± 0.001 | 0.047 ± 0.000 | 0.706 ± 0.002 | 0.512 ± 0.003 | 0.903 ± 0.000 |
| klue-roberta_ctxhead_D1 | 2 | 0.872 ± 0.002 | 0.967 ± 0.001 | 0.711 ± 0.008 | 0.061 ± 0.001 | 0.693 ± 0.010 | 0.452 ± 0.004 | 0.881 ± 0.002 |
