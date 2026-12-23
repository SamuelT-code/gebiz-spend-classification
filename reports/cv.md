# Cross-validation

Macro-F1 per validation year. The test set is not used here.

| Model | 2022 | 2023 | 2024 | Mean macro-F1 | Mean accuracy |
| --- | --- | --- | --- | --- | --- |
| majority | 0.030 | 0.056 | 0.047 | 0.044 | 0.219 |
| keyword | 0.313 | 0.288 | 0.329 | 0.310 | 0.314 |
| tfidf_plain | 0.411 | 0.480 | 0.481 | 0.457 | 0.550 |
| tfidf_tender | 0.460 | 0.442 | 0.460 | 0.454 | 0.547 |
| tfidf_english | 0.366 | 0.434 | 0.442 | 0.414 | 0.525 |
| emb | 0.581 | 0.607 | 0.593 | 0.594 | 0.643 |
| setfit_bge_10 | 0.457 | 0.518 | 0.613 | 0.529 | 0.646 |
| setfit_bge_20 | 0.501 | 0.543 | 0.673 | 0.572 | 0.690 |
| setfit_mpnet_10 | 0.522 | 0.693 | 0.729 | 0.648 | 0.729 |
| setfit_mpnet_20 | 0.564 | 0.622 | 0.719 | 0.635 | 0.700 |
| llm | 0.612 | 0.654 | 0.569 | 0.612 | 0.644 |

Main model: setfit_mpnet_10. Compared with: tfidf_plain. Threshold: 0.81.
