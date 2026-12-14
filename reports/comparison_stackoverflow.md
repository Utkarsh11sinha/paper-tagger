# Test-set comparison: Stack Overflow questions (production versions)

| Metric | TF-IDF + OneVsRest LogisticRegression (v1) | sentence-transformers/all-MiniLM-L6-v2 (fine-tuned) (v1) |
|---|---:|---:|
| Micro F1 | 0.5374 | 0.6171 |
| Macro F1 | 0.4576 | 0.5552 |
| Samples F1 | 0.5349 | 0.6267 |
| Micro precision | 0.6176 | 0.6614 |
| Micro recall | 0.4756 | 0.5784 |
| Precision@1 | 0.6250 | 0.7161 |
| Precision@3 | 0.3177 | 0.3594 |
| Recall@3 | 0.6567 | 0.7496 |
| Exact match | 0.3594 | 0.4193 |
| Hamming loss (lower is better) | 0.0245 | 0.0215 |
| Tuned threshold | 0.3500 | 0.3750 |
