## Experiment I: what the model relies on (`klue-roberta-large_article_D1_s2`, test, threshold 0.529 from validation)

| test input | lines changed | F1 | AUROC | middle F1 | F1 change |
|---|---|---|---|---|---|
| original test | 0.000 | 0.825 | 0.940 | 0.573 | 0.000 |
| no_connectives | 0.106 | 0.818 | 0.936 | 0.562 | -0.007 |
| drop_ai_words | 0.167 | 0.777 | 0.926 | 0.529 | -0.048 |
| drop_human_words | 0.382 | 0.801 | 0.928 | 0.526 | -0.023 |
| drop_marker_words | 0.488 | 0.785 | 0.922 | 0.501 | -0.039 |
| no_punctuation | 0.564 | 0.731 | 0.913 | 0.467 | -0.094 |
| shuffle_lines | 1.000 | 0.751 | 0.886 | 0.438 | -0.073 |

Removed AI-ward words: 뒤, 여러, 가운데, 역시, 데, 같은, 새로, 이, 한층, 아울러, 두, 내놓은, 두고, 담겼다, 탓에, 처음, 그, 쓸, 만든, 분야의

Removed human-ward words: 대한, 통해, 있는, 말했다, 또, 및, 경우, 관계자는, 다양한, 후, 대해, 특히, 중, 대비, 위해, 등, 위한, 하지만, 따르면, 또한

The marker words are chosen by log-odds only, so they include function words (이, 그, 등, 위한, ...). Dropping them removes more than style words and changes many lines (see 'lines changed').
