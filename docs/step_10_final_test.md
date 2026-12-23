# Step 10: Final evaluation on the test sets

## Goal

Measure the frozen model **once** on data that played no part in any choice, and say what
the numbers mean.

- **Frozen candidate:** the step-6 linear SVM (word 1-2 TF-IDF, lemmatized de-leaked text,
  alpha 0.1). Random setting: the saved step-9 model. Source setting: the same settings fitted
  on the source split's train rows.
- **References** (not candidates): always "real" (dummy), and the step-5 TF-IDF + logistic
  regression baseline.
- **Not included:** the step-8 transformer, because its Colab run isn't done (see Decisions).

> A fake news classifier learns patterns of style, source and topic in *this* dataset.
> It does not check facts.

---

## Concepts

### 1. Why the test set is used once

Every time you look at a score and change something, that score becomes a little optimistic:
you kept the changes that happened to help on *those* articles (step 6, selection bias). The
test set is the one score that no decision has touched. That only holds if nothing is chosen
from it. So the protocol (models, metrics, threshold, interval method) was **written into
`docs/decisions.md` before the run**, the code was **dry-run on validation** (it reproduced
the known 0.9586 / 0.9373 / 0.9383), and then it ran on test once.

### 2. Bootstrap confidence intervals

A test score comes from one sample of articles. Draw the same number of articles again from
the test set *with replacement*, recompute the metric, and repeat 1,000 times. The middle
95% of those scores is a **95% bootstrap interval**: roughly the range the score would move
in if we had drawn a different test set from the same source.

Rewritten copies of a story (near-duplicate groups, step 4) aren't independent, so they are
resampled **together** (a *cluster bootstrap*). With copies treated as separate articles,
the interval would look narrower than it really is.

### 3. Paired comparison

To compare two models, resample the **same** articles for both and look at the difference.
Hard articles are hard for both models, so the paired interval is much tighter than comparing
two separate intervals.

---

## What I did

- `src/fake_news/final.py`: `bootstrap_ci` (resampling by group), `paired_diff_ci`, `evaluate`.
- `tests/test_final.py`: 7 tests. Macro-F1 matches scikit-learn, intervals are reproducible,
  groups stay whole, and duplicated rows give wider intervals under the group bootstrap.
- `notebooks/10_final_test.ipynb`: reads `STEP10_SPLIT` (`val` for the dry run, `test` by
  default). Outputs: `reports/metrics/step10_final_test.json`,
  `reports/figures/step10_confusion.png`, `reports/figures/step10_scores.png`.

Run it again with:

```bash
cd notebooks && jupyter nbconvert --to notebook --execute --inplace 10_final_test.ipynb
```

(about 2 minutes; it needs `models/step09_svm_random.joblib` from step 9 and the step-5 models).

---

## Results (test sets, one run)

### A. Scores with 95% intervals

| Model | Test set | n | Macro-F1 | Accuracy | ROC-AUC | Recall real | Recall fake |
|---|---|---|---|---|---|---|---|
| **Linear SVM (chosen)** | R (random) | 9,171 | **0.9538** [0.9495, 0.9578] | 0.9544 | 0.9914 [0.9900, 0.9927] | 0.955 | 0.953 |
| TF-IDF + logreg (step 5) | R | 9,171 | 0.9269 [0.9212, 0.9324] | 0.9279 | 0.9810 | 0.929 | 0.927 |
| Dummy (always "real") | R | 9,171 | 0.3597 | 0.5619 | 0.5 | 1 | 0 |
| **Linear SVM (chosen)** | S (unseen outlets) | 17,392 | **0.8282** [0.8228, 0.8337] | 0.8295 | 0.9170 [0.9130, 0.9209] | 0.754 | 0.903 |
| TF-IDF + logreg (step 5) | S | 17,392 | 0.7856 [0.7795, 0.7921] | 0.7896 | 0.8750 | 0.664 | 0.911 |
| Dummy (always "real") | S | 17,392 | 0.3297 | 0.4919 | 0.5 | 1 | 0 |

**SVM − baseline, paired:** R macro-F1 +0.027 [+0.022, +0.031]; S macro-F1 +0.043
[+0.037, +0.047]; S ROC-AUC +0.042 [+0.039, +0.045]. The SVM won in all 1,000 resamples.
The step-6 choice holds up on unseen data, and its advantage is **larger** on new outlets.

### B. Validation vs test

| Setting | Validation macro-F1 | Test macro-F1 | Gap |
|---|---|---|---|
| R (same outlets) | 0.9586 | 0.9538 | −0.005 |
| S (val = same outlets as train; test = new outlets) | 0.9563 | 0.8282 | **−0.128** |

- **R:** a gap of half a point. That's the size you'd expect from selection bias plus sampling
  noise (the R test interval is ±0.004). The validation-based choices were not overfitted.
- **S:** the 13-point drop is the cost of **meeting new outlets**, not overfitting. The source
  split's validation set has the same outlets as its training set, and there the model scores
  0.956. This is the main result of the project: on outlets it has seen, the model looks
  excellent. On new ones it is clearly worse.

### C. Unseen outlets: where it fails (S test, `reports/figures/step10_confusion.png`)

| Outlet group (true label) | n | Error rate | Median score | Inside the margin |
|---|---|---|---|---|
| Breitbart (real) | 2,329 | **45.5%** | −0.06 | 91% |
| NYT (real) | 6,221 | 16.8% | −0.54 | 81% |
| "Featured image"/Getty sites (fake) | 8,836 | 9.7% | +0.67 | 73% |

- Breitbart, labelled real in WELFake, is close to a coin flip. Its style (partisan, web-native)
  is what the model learned as "fake". That makes it a **style** classifier, as expected.
- On new outlets the scores **shift towards "fake"** (`reports/figures/step10_scores.png`):
  the real articles' scores bunch just below 0 instead of around −1.3. The ROC-AUC (0.917)
  is much better than the macro-F1, so a different threshold would help. But choosing it
  here would be tuning on test, so it stays at 0.

### D. The margin band on test

| Test set | Inside the margin | Error inside | Error outside | Errors that are inside |
|---|---|---|---|---|
| R | 39.4% | 11.3% | **0.20%** | 97.4% |
| S | **78.5%** | 21.2% | 1.9% | 97.6% |

On new outlets the model is **unsure far more often** (78.5% inside the margin vs 39.4%), and
that is honest: outside the margin it still makes only 1.9% errors. This is better than the
step-6 cross-source validation suggested (25% errors outside the margin). That validation
trained on Reuters as the only real outlet, while the source split's training set also has
4,205 real articles from other outlets. **More varied real sources in training make the model
transfer better.**

---

## Decisions (this step)

| Choice | Why | Rejected |
|---|---|---|
| Protocol written in `decisions.md` before the run; code dry-run on validation first | Nothing can be chosen from the test scores | Iterating on test |
| One candidate (the SVM) + two references | The comparison is fixed by earlier steps; references give scale | Testing several candidates and keeping the best (selection on test) |
| Cluster bootstrap by near-duplicate group, 1,000 resamples, percentile intervals | Rewritten copies aren't independent | Resampling rows (too narrow) |
| Threshold 0, even though S shows a clear shift | Picking a threshold on test is tuning on test | Re-thresholding on S test |
| Transformer **excluded** | Its Colab run isn't done. If run later, its test score is a separate, later result and must not decide between it and the SVM | Waiting indefinitely |

---

## Conclusion of the project

1. **On the outlets it was trained on**, a linear SVM on de-leaked, lemmatized word 1-2-grams
   separates WELFake's "real" and "fake" articles with test macro-F1 **0.954**.
2. **On outlets it has never seen**, macro-F1 falls to **0.828**. Real articles from a partisan
   real outlet (Breitbart) are misclassified 46% of the time.
3. What it learned is mostly **outlet style and topic**: wire-service phrasing (`say`,
   `on thursday`) points to "real", web/partisan style to "fake" (step 7). Labels come from the
   site an article was taken from, not from checking it (steps 1–2).
4. **It cannot tell whether an article is true.** It is a reasonable tool for "does this look
   like the outlets labelled fake in WELFake?", and the margin band says when it is unsure.

---

## Limits, and what industry uses today

- One test run of one model. The intervals cover sampling noise, not the choice of dataset:
  WELFake is 2016–2017 US political news, and a different collection would give different numbers.
- The source test set is only three outlet groups. Breitbart alone drives most real-class errors.
- **Industry practice:** report test results with intervals over several seeds or folds, test
  on **out-of-distribution** data (new outlets, new time periods) as a standard part of
  evaluation, and keep a model card listing where the model should *not* be used. For
  misinformation work proper, the strongest systems combine claim detection, evidence retrieval
  and verification, and track source reliability separately from article content.

---

## Check your understanding

1. Why was the code first run with `STEP10_SPLIT=val`?
2. The S test ROC-AUC (0.917) is much better than its macro-F1 (0.828). What does that tell you,
   and why not fix it here?
3. Why is the S validation score (0.956) not a warning that the model was overfitted?

<details>
<summary>Answers</summary>

1. To find bugs without looking at the test set. A bug found after the test run tempts you to
   "fix and re-run", and each re-run is a choice made after seeing test scores.
2. The model still ranks articles well, but its scores have shifted, so a fixed threshold of 0
   puts many real articles on the "fake" side. Moving the threshold could help, but picking it
   with test data makes the test score optimistic. It would need a separate set of unseen-outlet
   articles.
3. The S validation articles come from the same outlets as the S training articles, so it measures
   the same thing as R validation. The drop to 0.828 on test comes from the new outlets, not from
   tuning: the R test score (0.954, same outlets) barely moved.

</details>

---

## Exercise

1. In `step10_final_test.json`, compare the margin band on R and S. If you only acted on
   predictions outside the margin, what share of S articles would you act on, and what error
   rate would you get?
2. If the transformer is run later: score it on both test sets with the same notebook (add it
   to `scores()`), and report it as a separate result, next to (not instead of) the SVM.
