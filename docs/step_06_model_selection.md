# Step 6: Model selection (validation only)

## Goal

Compare feature types, classifiers, regularization strengths and preprocessing options,
and choose **one** configuration, using validation data only. Both test sets stay
untouched.

Because every validation score so far came from the same outlets as the training data,
this step adds a second, harder validation: **cross-source** (train on some outlets,
validate on others).

> A fake news classifier learns patterns of style, source and topic in *this* dataset.
> It does not check facts.

---

## Concepts

### 1. Hyperparameters and model selection

**Weights** are learned from the training data. **Hyperparameters** are chosen *before*
training: the n-gram range, the regularization strength `alpha`, the classifier type,
the preprocessing flags. Model selection = try several, score each on validation, keep
one.

**Selection bias.** If you try 50 settings, the best validation score is a bit too
optimistic: the winner was partly chosen by luck on those particular articles. That's
why the **test** set must not be used for choosing, and why tiny differences between the
top settings shouldn't be over-interpreted.

**How big is "tiny"?** With 9,163 validation articles and a score around 0.96, the
standard error of accuracy is about √(0.96 × 0.04 / 9163) ≈ **0.002**. Differences smaller
than that are noise.

### 2. Three linear classifiers

- **Logistic regression** (step 5): weights + sigmoid → a probability.
- **Linear SVM** (`LinearSVC`): also one weight per feature, but it places the boundary
  so that the margin between the classes is as wide as possible. It gives a score, not a
  probability. Strength: `C`. Here `alpha = 1/C` so all three models share the convention
  "larger alpha = simpler model".
- **Complement naive Bayes**: counts how typical each word is of each class, assuming words
  are independent. Very fast. Its `alpha` is *smoothing* (a pseudo-count added to every
  word).

### 3. Word vs character n-grams

- **Word n-grams**: `said on`, `don t`.
- **Character n-grams** (`char_wb`, 3–5 letters inside word boundaries): ` sai`, `said`,
  `aid `. They handle misspellings and word variants (`elect`, `election`, `elected`
  share pieces) but produce many more, less readable features.

### 4. Two validation settings

| | Train | Validate on | Question |
|---|---|---|---|
| **R** (random) | random-split train (42,767) | random-split val (9,163) | How good is it on articles like the training ones? |
| **X** (cross-source) | Reuters real + "other" fake (34,554) | "other" real (4,997) + `[VIDEO]`-title sites (3,323) + 21WIRE (734) (9,054 in total) | Does it transfer to outlets it hasn't seen? |

X uses only the source split's train + val rows, so the held-out sources (NYT, Breitbart,
Featured-image sites) remain untouched for the final test. Validation rows that share a
near-duplicate group with a training row are removed.

### 5. Threshold vs ranking

A classifier gives each article a **score**, then applies a **threshold** (0.5 probability,
or 0 for an SVM): above = fake, below = real.

- **Macro-F1** depends on both the score and the threshold.
- **ROC-AUC** only depends on the *ranking*: are fake articles scored higher than real ones?

When the data shifts (new outlets), all scores can move in one direction. The ranking may
still be good while the threshold is now in the wrong place. Then macro-F1 collapses but
ROC-AUC stays decent. That's what happens here.

---

## What I did

| File | What it contains |
|------|------------------|
| `src/fake_news/experiments.py` | `FEATURES` (word 1-2, word 1-3, char 3-5, word+char), `build_classifier` (logreg / linear SVM / complement NB, one `alpha` each), `scores_for_class1`, `cross_source_sets`, `fit_score`, `build_pipeline`; for the chosen model: `model_texts`, `chosen_options`, `build_chosen_pipeline`. |
| `tests/test_experiments.py` | 18 tests: every feature × classifier learns a toy task, SVM alpha = 1/C, cross-source sets never use test-split rows and drop shared groups, model text layout, config round trip. |
| `src/fake_news/data.py` | `load_modelling_data` now also returns `split_group`. |
| `notebooks/06_model_selection.ipynb` | Stages A (features × classifiers), B (strength sweep), C (preprocessing options), summary (executed). |
| `configs/config.yaml` | New `model:` section with the choice. |
| `reports/metrics/step06_experiments.csv` | Every run (94 rows: configuration × setting, with metrics and fit time). |
| `reports/metrics/step06_model_selection.json` | Rule, choice, top 10, baseline. |
| `reports/figures/step06_alpha_sweep.png` | macro-F1 vs alpha, R and X. |

### Key lines explained

**One matrix in memory at a time.** The first run crashed (out of memory on this 8 GB
laptop) because it kept every feature matrix for both settings. The notebook now builds the
matrix for one feature set and one setting, runs every classifier and strength on it, then
frees it:

```python
for setting in SETS:
    Xtr, Xva = build_matrices(feat, setting, texts)
    for clf_name, alpha in configs:
        ...
    del Xtr, Xva; gc.collect()
```

Peak memory is now about 3.2 GB (word + char features, measured with `/usr/bin/time -l`).

**Word + char without fitting twice.** A `FeatureUnion` just puts the two TF-IDF matrices side
by side, so `sp.hstack([word, char])` gives the same matrix.

**The selection rule** (`pick`):

```python
near = t[t["macro_f1 R"] >= t["macro_f1 R"].max() - 0.002]
return near.sort_values(["roc_auc X", "alpha"], ascending=False).iloc[0]
```

Best macro-F1 on R. Among everything within 0.002 (the noise level), the best ranking on new
sources, then the simplest model.

---

## Results (real numbers from this run)

### A. Features × classifiers (alpha = 1)

| Features | Classifier | macro-F1 R | ROC-AUC X | macro-F1 X | recall real X |
|---|---|---|---|---|---|
| word 1-2 | linear SVM | **0.9581** | 0.8434 | 0.5139 | 0.219 |
| word 1-3 | linear SVM | 0.9571 | 0.8355 | 0.5191 | 0.226 |
| word 1-2 + char 3-5 | linear SVM | 0.9567 | **0.8505** | 0.5163 | 0.223 |
| char 3-5 | linear SVM | 0.9439 | 0.8384 | 0.5362 | 0.252 |
| word 1-2 + char 3-5 | logreg | 0.9423 | 0.8261 | 0.5475 | 0.269 |
| word 1-2 *(step-5 baseline)* | logreg | 0.9373 | 0.8124 | 0.5604 | 0.287 |
| word 1-3 | logreg | 0.9353 | 0.7988 | 0.5683 | 0.300 |
| char 3-5 | logreg | 0.9292 | 0.8143 | 0.5659 | 0.299 |
| word 1-2 | complement NB | 0.8474 | 0.7775 | 0.6918 | 0.551 |
| word 1-3 | complement NB | 0.8395 | 0.7792 | 0.7041 | 0.575 |
| char 3-5 | complement NB | 0.8401 | 0.7156 | 0.6298 | 0.445 |
| word 1-2 + char 3-5 | complement NB | 0.8164 | 0.7697 | 0.7062 | 0.620 |

- **Classifier matters most**: linear SVM > logistic regression > naive Bayes, for every
  feature set.
- **Features matter little**: word 1-2 is as good as word 1-3 or word + char, and much
  cheaper (2 s to fit vs 17 s for word + char).

### B. Strength sweep (`reports/figures/step06_alpha_sweep.png`)

| Classifier | alpha | macro-F1 R | ROC-AUC X | macro-F1 X |
|---|---|---|---|---|
| linear SVM | 0.1 | **0.9599** | **0.8479** | 0.5057 |
| linear SVM | 0.3 | 0.9597 | 0.8467 | 0.5077 |
| linear SVM | 1.0 | 0.9581 | 0.8434 | 0.5139 |
| linear SVM | 10 | 0.9428 | 0.8232 | 0.5508 |
| logreg | 0.03 | 0.9554 | 0.8398 | 0.5244 |
| logreg | 1.0 | 0.9373 | 0.8124 | 0.5604 |
| logreg | 3.0 | 0.9214 | 0.7949 | 0.5854 |
| complement NB | 0.01 | 0.8936 | 0.7299 | 0.5521 |
| complement NB | 1.0 | 0.8474 | 0.7775 | 0.6918 |

(word 1-2 features; all rows in `step06_experiments.csv`.)

Less regularization (smaller alpha) is better in-distribution for logreg and the SVM: the
step-5 default (alpha = 1) was too strong. More regularization raises cross-source macro-F1,
but **not** cross-source ROC-AUC: it only makes the scores less extreme, so fewer of them
cross the badly placed threshold.

### C. Why cross-source macro-F1 is so low

Per-class recall on X (word 1-2): the models call **most real articles from unseen
outlets "fake"**.

| Classifier | alpha | recall real | recall fake | ROC-AUC |
|---|---|---|---|---|
| linear SVM | 0.1 | 0.208 | 0.993 | 0.848 |
| logreg | 1.0 | 0.287 | 0.973 | 0.812 |
| complement NB | 1.0 | 0.551 | 0.871 | 0.778 |

Trained with only Reuters as "real", the models learned **"real = sounds like Reuters"**. A
real article from another outlet doesn't, so it's called fake. The ranking still carries
signal (ROC-AUC 0.85 is well above 0.5), but the threshold no longer fits. This is the
clearest evidence so far that, in this dataset, "real vs fake" is largely "which kind of
outlet".

**The selection rule changed after the first run.** The rule set up before running was
"mean of R and X macro-F1". It picked complement naive Bayes (word 1-3, alpha = 1): 0.84 on R
vs 0.96 for the SVM, and the *worst* ranking on X (ROC-AUC 0.78). Its X macro-F1 was higher
only because its scores are less extreme, a threshold effect. I replaced the rule with the one
above. Changing a rule after seeing results is a risk (it can be used to pick a favourite), so
both rules and both outcomes are recorded here and in `step06_model_selection.json`.

### D. Preprocessing options (linear SVM, word 1-2, alpha 0.1)

| Text | macro-F1 R | ROC-AUC X |
|---|---|---|
| default (step 3) | **0.9599** | 0.8479 |
| numbers → `0` | 0.9596 | 0.8476 |
| no `!` or `?` | 0.9594 | 0.8293 |
| **lemmatized** | 0.9586 | **0.8503** |
| stopwords removed | 0.9533 | 0.8205 |

- **Stopword removal hurts** both scores (−0.007 R, −0.027 X): function words carry style,
  as expected in step 3.
- **Removing `!` and `?` hurts transfer** (−0.019 X ROC-AUC) more than in-distribution:
  emphatic punctuation is a style cue shared by many fake outlets, not one site's quirk.
- **Lemmatization and numbers → `0`** change little.

### E. The choice

By the rule: **lemmatized text, word 1-2 TF-IDF, linear SVM, alpha = 0.1 (C = 10)**.

| | Step-5 baseline | **Chosen** |
|---|---|---|
| macro-F1 R | 0.9373 | **0.9586** |
| ROC-AUC X | 0.8124 | **0.8503** |
| macro-F1 X | 0.5604 | 0.5049 |
| fit time (R) | 1.8 s | 8.2 s |

**Honest caveat.** The top 5 configurations are within 0.0013 on R and 0.021 on X. The
lemmatized and default versions are tied within noise (0.9586 vs 0.9599 on R, 0.8503 vs 0.8479
on X). Lemmatization wins only through the tie-break. Switching `model.text_options.lemmatize`
to `false` in the config would be an equally defensible choice. What *is* clear: a linear SVM
with weaker regularization than the step-5 default, and word 1-2-grams, beat the baseline by
about 2 points in-distribution and 4 points of cross-source ROC-AUC.

**What did not get better:** cross-source macro-F1 (≈ 0.50). No setting fixes the source
problem. That's a property of the data, and it's the main limit to report.

---

## Decisions (this step)

| Choice | Why | Rejected |
|---|---|---|
| Two validation settings (R, X) | R alone can't show whether a setting transfers to new outlets | R only |
| X built from the source split's train + val | Never touches any test set | Using the source test for selection |
| Staged search (A → B → C) instead of a full grid | 4 × 3 × 5 × 5 settings × 2 settings would take hours on a laptop | Full grid |
| Selection: best R macro-F1; within 0.002, best X ROC-AUC, then larger alpha | 0.002 ≈ noise; ROC-AUC measures transfer independent of the threshold | Mean of R and X macro-F1 (first rule: picks naive Bayes through a threshold effect) |
| Chosen: lemmatized, word 1-2, linear SVM, alpha 0.1 | Rule outcome; tied within noise with the default text | Word + char (no better, 7× slower) |
| Model text rebuilt from `deleaked.parquet` with `model.text_options`, not by re-running step 3 | Step 3–4 outputs and the splits stay unchanged | Changing `preprocess.lemmatize` and re-running steps 3–5 |
| One feature matrix in memory at a time | The first run ran out of memory (8 GB laptop) | Caching all matrices |

---

## Limits, and what industry uses today

- **The chosen threshold won't fit new outlets.** In deployment, scores would need
  re-calibration on a sample of labelled articles from the target sources (Platt scaling,
  isotonic regression, or simply choosing a new threshold).
- **Selection bias**: the chosen model's validation score (0.9586) is slightly optimistic.
  The final test gives the unbiased number.
- X has only one "real" outlet in training (Reuters), so it's a severe test. The source test
  (step 10) trains on Reuters + other real outlets.
- **Industry practice:** hyperparameter search is usually automated (`GridSearchCV`,
  `RandomizedSearchCV`, Optuna) with cross-validation on the training set, often
  **grouped by source** (`GroupKFold`) when generalization to new sources matters. For
  robustness to new domains, teams use domain-adaptation methods or simply train on more
  diverse sources, which usually helps more than any hyperparameter.

---

## Check your understanding

1. Why can macro-F1 on X be 0.51 while ROC-AUC on X is 0.85?
2. Stronger regularization raised X macro-F1 (0.51 → 0.55) but lowered X ROC-AUC
   (0.848 → 0.823). How can both happen?
3. Why does removing `!`/`?` hurt X much more than R?
4. Why not pick the configuration by its source-**test** score instead of X?

<details>
<summary>Answers</summary>

1. ROC-AUC only checks the ranking: most fake articles still get higher scores than most real
   ones. Macro-F1 also needs the threshold to be right, and on new outlets the real articles'
   scores moved towards "fake", so 79% of them land on the wrong side.
2. Regularization shrinks the weights, so scores move closer to the threshold. Fewer real
   articles get extreme "fake" scores, so more cross back to "real" (better macro-F1), but the
   model also uses its features less sharply, so the ranking is slightly worse (lower AUC).
3. In R, the model can recognize fake outlets by many site-specific words, so losing `!`/`?`
   barely matters. In X, the fake outlets are new, so site-specific words don't help, and
   general style cues like `!` are among the few that transfer.
4. Then the test set would be used to choose, and its score would no longer be an unbiased
   estimate (selection bias). The test must be looked at once, after every choice is made.

</details>

---

## Exercise

In `step06_experiments.csv`, for the chosen configuration on X:

1. The SVM's decision scores are not probabilities. Re-fit it in the notebook on X-train and
   find the threshold (instead of 0) that maximizes macro-F1 on X-val. What macro-F1 do you
   get?
2. Why would choosing that threshold on X-val and then reporting macro-F1 on X-val be
   cheating, and how could you avoid it?
