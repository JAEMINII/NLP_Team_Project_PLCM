## Experiment J: interpretable feature model (logistic regression, train split)

Groups are added greedily by validation AUROC; test F1 uses the validation threshold.

| step | feature group added | validation AUROC | test F1 | test AUROC |
|---|---|---|---|---|
| 1 | + article context | 0.676 | 0.518 | 0.677 |
| 2 | + position | 0.706 | 0.535 | 0.698 |
| 3 | + marker words | 0.716 | 0.547 | 0.714 |
| 4 | + length | 0.721 | 0.552 | 0.719 |
| 5 | + ending | 0.724 | 0.555 | 0.722 |
| 6 | + connective | 0.726 | 0.557 | 0.724 |
| 7 | + punctuation | 0.726 | 0.559 | 0.726 |

### Largest weights of the full model (standardised features; positive = AI-ward)

| feature | weight |
|---|---|
| context: article word balance | 0.538 |
| ends with 말했다 (human-ward) | -0.446 |
| word 말했다 (human-ward) | 0.427 |
| position: log article lines | -0.313 |
| context: neighbour word balance | 0.218 |
| word 담겼다 (AI-ward) | 0.207 |
| length: log words | 0.186 |
| starts with 특히 | -0.167 |
| ends with 담겼다 (AI-ward) | -0.162 |
| context: article ending balance | 0.148 |
| word 또 (human-ward) | -0.125 |
| word 뒤 (AI-ward) | 0.117 |
| punct: quote | -0.114 |
| word 여러 (AI-ward) | 0.113 |
| position: first line | 0.098 |

Overlapping features share their weight and can get opposite signs (for example the word 말했다 and the ending 말했다.); read them together, and read weights by feature group rather than one by one.
