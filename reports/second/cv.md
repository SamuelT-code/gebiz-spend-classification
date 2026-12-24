# Cross-validation of the second version

Macro-F1 per validation year. No newer tender is used here.

| Model | 2022 | 2023 | 2024 | Mean macro-F1 | Mean accuracy |
| --- | --- | --- | --- | --- | --- |
| setfit_mpnet_10 | 0.522 | 0.693 | 0.729 | 0.648 | 0.729 |
| student_5 | 0.663 | 0.640 | 0.784 | 0.696 | 0.781 |
| student_10 | 0.797 | 0.812 | 0.797 | 0.802 | 0.832 |
| student_20 | 0.786 | 0.796 | 0.786 | 0.789 | 0.831 |
| both | 0.774 | 0.757 | 0.764 | 0.765 | 0.808 |
| llm | 0.847 | 0.850 | 0.925 | 0.874 | 0.882 |

All three years together:

- setfit_mpnet_10: threshold 0.83, 55% automatic, 92.6% of those right
- student_5: threshold 0.54, 33% automatic, 93.2% of those right
- student_10: threshold 0.83, 25% automatic, 94.6% of those right
- student_20: threshold 0.93, 70% automatic, 92.2% of those right
- both: threshold 0.71, 62% automatic, 92.7% of those right
- llm: threshold 0.99, 92% automatic, 92.1% of those right

Chosen: llm. Small model for the app: student_10.
