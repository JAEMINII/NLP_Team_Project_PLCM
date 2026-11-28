## Experiment D: unseen provider (test articles of that provider)

| held-out provider | F1 trained on all | F1 provider unseen | drop | AUROC all | AUROC unseen | F1 on seen providers (unseen model) |
|---|---|---|---|---|---|---|
| GPT (OpenAI) | 0.875 | 0.688 | 0.186 | 0.962 | 0.880 | 0.854 |
| Claude (Anthropic) | 0.876 | 0.803 | 0.073 | 0.962 | 0.923 | 0.859 |
| Gemini (Google) | 0.880 | 0.720 | 0.160 | 0.960 | 0.888 | 0.874 |

Thresholds are chosen on validation without the held-out provider, for both models.
