# Evaluation rules

Fixed before any model was scored, so that no rule can be picked after seeing a result.

## Question

What share of tenders can be categorised automatically while at least 90% of those answers are right? The 90% is a target to test, not a result.

## Labels

- 400 tenders, 80 per financial year, drawn with seed 42 from tenders whose description has at least two words.
- Each tender gets one category from [categories.csv](categories.csv), following the [labelling guide](labelling_guide.md), or "unclear" when the text does not say enough.
- The labeller sees the description and the agency. The award date and the tender number stay hidden, because they would show which tenders are in the test set.
- Test tenders can be labelled a second time without seeing the first label. The agreement is reported as Cohen's kappa with a 95% bootstrap interval, and the first labels stay as they are.
- Draft labels were used to try out the code. They were removed, with every model trained on them, before the final labelling.
- A category with fewer than 15 labels is merged into "misc". This uses label counts only and happens before any model is scored.
- Labels do not change after a model has been scored.

## Split

- The newest quarter of the 400 is the test set. The cutoff is a date in `data/labels/split.json`, so tenders awarded on one day stay together.
- Every choice comes from cross-validation on the older tenders, in three expanding folds: train on 2021 and validate on 2022, train on 2021-2022 and validate on 2023, train on 2021-2023 and validate on the 2024 tenders before the cutoff.

## Models

Majority class, keyword rules, TF-IDF with logistic regression (three stop word lists), sentence embeddings with logistic regression, SetFit (two encoders, 10 or 20 iterations), and an open-weights LLM (Qwen3-4B) without training, whose answer can only be one of the category names. The keyword rules and the LLM prompt use only the official GeBIZ category names, so they were not tuned on any tender. The LLM is only a comparison. It cannot become the main model, because it gives no confidence score to build a review queue on.

- Main metric: macro-F1, averaged over the three folds. Accuracy is reported next to it.
- Start from TF-IDF. Move to embeddings, then to SetFit, only if the average is at least 0.02 higher and it wins in at least two folds.
- The main model is compared with TF-IDF, or with the best neural model if TF-IDF is the main model. Both are also trained on 50, 100, 200 and all training tenders with three seeds, to see whether more labels would help.

## Threshold

A tender is automatic when the model's highest probability reaches the threshold. The threshold is the lowest value where out-of-fold accuracy (folds 2 and 3) is at least 90%, there and at every higher threshold that still covers 20 tenders. If there is none, I report that the target was missed.

Unclear tenders are left out of macro-F1. For the threshold, coverage and accuracy they count like any other tender, and an automatic answer on one counts as wrong. In real use nobody removes them first.

## Test and audit

- Models, threshold and test predictions are frozen with checksums and committed. Then the test set is opened once for all models, with 95% intervals from 1,000 bootstrap resamples.
- About 100 test tenders give a wide interval, roughly 8 points either way if 55 of them are automatic and 90% are right. So after the freeze 150 more tenders are drawn at random (seed 42) from those awarded since the cutoff, outside the 400, that the frozen model decides automatically. They are labelled the same way, without showing the model's answers.
- Accuracy is reported for the test set, the audit, and both together. Nothing is tuned afterwards.

## Second version

Written on 23 December 2026, after the first version was scored and before anything below was trained. The first version missed the target: 60 of 79 automatic answers were right in the test and 131 of 150 in the audit. Those results stay as they are.

What changes:

- 299 labels are few, and no model has ever read the guide that explains them. An open-weights LLM (Qwen3-14B) now reads the category list, the guide and the labelled tenders of earlier years, and gives every category a probability for 2,000 unlabelled tenders from the same years. A small encoder, the one SetFit started from, learns from the hand labels and from those answers. Only the small model is used afterwards.
- The first threshold came from models trained on 159 and 239 tenders and was used on one trained on 299, which was surer of itself but not more accurate. Now each fold and the final model learn from the same number of unlabelled tenders, so their confidence should mean the same thing.

Rules:

- The folds are the same. No test or audit label is used to train or to choose.
- Candidates, simplest first: the first version, the small model, and the average of the two. Moving on takes a gain of 0.02 in mean macro-F1 and a win in at least two folds, as before. The LLM's own score is shown for comparison.
- The threshold follows the old rule on all three folds, and the lower end of a one-sided 80% interval also has to reach 90%. A threshold that only just reaches the target tends to be a lucky one.
- Predictions, model and threshold are frozen with checksums and committed, then scored once on the 250 labelled tenders awarded since the cutoff. The audit only has tenders the first version was sure about, so each labelled tender counts for the number of tenders it stands for.

What to keep in mind when reading the result:

- This is the second use of the test tenders, and the second version was designed after seeing how the first one did on them. A new sample would be a stricter check.
- The guide was finished with the 400 descriptions at hand, so its rules may fit the test tenders a little better than new ones. The audit tenders were drawn after that.

### Changed after cross-validation

Also written on 23 December 2026, when no newer tender had been scored with the second version yet.

By the rules above, the small model won with a mean macro-F1 of 0.696, against 0.648 for the first version. The LLM it learned from reached 0.874. On the 220 validation tenders the LLM was right 193 times, the small model 171 times and the first version 160 times. The LLM was left out of the candidates because it needs a GPU, but one GPU run is enough to sort every tender in the data, so with a gap this wide that is not a good reason. What changes:

- The LLM joins the candidates, last in line and under the same rule.
- The small model stays, because it runs on a normal computer and the app needs that. Five epochs were too few: its median confidence was about 0.5, while most of the answers it learned from were above 0.99. It is also trained for 10 and 20 epochs, and the number with the best mean macro-F1 is kept, the way the settings of the first version were picked.
- The first version, the small model and the chosen one are frozen together and scored in the same run, and all three are reported.

The LLM's cross-validation score may flatter it. It reads the guide, and the guide was finished with the validation tenders at hand. The audit tenders were drawn after that, so they are the fairer check.
