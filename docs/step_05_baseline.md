# Step 5: Baseline: TF-IDF + logistic regression

## Goal

Build a **simple, fast, explainable** model that every later model must beat:

- turn each article into numbers with **TF-IDF** (words and word pairs);
- classify with **logistic regression**;
- measure it on **validation** only. Both test sets stay untouched until the final step.

We also measure two reference points: the "floor" (models that ignore the text) and the
score the same model would get **without** the step-3 de-leaking.

> A fake news classifier learns patterns of style, source and topic in *this* dataset.
> It does not check facts.

---

## Concepts

### 1. Bag of words and n-grams

A **bag-of-words** model forgets word order and keeps only which words appear (and how
often). Adding **bigrams** (pairs of neighbouring words) brings back a little order:
`new york`, `said on`, `don t`.

**Tiny example.** `"the senate voted"` → unigrams {the, senate, voted} + bigrams
{the senate, senate voted}.

### 2. TF-IDF

Each n-gram gets a weight in each article:

- **TF** (term frequency): how often it appears in the article. With
  `sublinear_tf=True` we use `1 + log(count)`, so 20 mentions don't count 20× more than one.
- **IDF** (inverse document frequency): `log(N / df)`, where df is how many articles contain
  it. Words in every article (`the`) get a weight near 0; rare words get a high weight.

Each article's vector is then scaled to length 1, so long articles don't dominate.
`min_df=3` drops n-grams seen in fewer than 3 training articles (typos, names), and
`max_df=0.95` drops those in more than 95% of them.

### 3. Logistic regression

It learns **one weight per n-gram** plus a bias. For an article it adds up
`weight × TF-IDF value` and turns the sum into a probability with the sigmoid function
`1 / (1 + e^(−sum))`. A positive weight pushes towards class 1 (fake), a negative one
towards class 0 (real). That's why it's explainable: you can read the weights.

**Regularization** (`alpha`) penalizes large weights. Larger `alpha` = simpler model.
scikit-learn 1.10 renamed the old `C` to `alpha = 1/C`. We use `alpha = 1.0`, the same as the
classic default `C = 1.0`. Tuning it is step 6.

### 4. The metrics

For the **fake** class (our positive class):

- **Precision**: of the articles flagged as fake, how many really are. Low precision =
  real articles wrongly flagged.
- **Recall**: of the fake articles, how many were caught.
- **F1**: harmonic mean of the two (high only if both are high).
- **Macro-F1**: average of the real-class F1 and the fake-class F1, so both classes
  count equally. Our main number, because the classes are 56/44 (step 4).
- **ROC-AUC**: the probability that a random fake article gets a higher "fake" score than a
  random real one. It doesn't depend on the 0.5 threshold.
- **Confusion matrix**: true class (rows) vs predicted class (columns).

**Tiny example.** 10 fake articles, the model flags 8 articles, 6 of them fake:
precision = 6/8 = 0.75, recall = 6/10 = 0.60, F1 = 2·0.75·0.60/(0.75+0.60) = 0.67.

### 5. Dummy baselines

A model that **ignores the text**: always predict the most frequent class, or guess at
random with the class proportions. They show the floor. With a 56% majority class,
"91% accuracy" sounds great but is only 35 points above doing nothing.

---

## What I did

| File | What it contains |
|------|------------------|
| `src/fake_news/baseline.py` | `build_tfidf_logreg` (pipeline), `build_dummy`, `top_coefficients`, `TOKEN_PATTERN`. |
| `src/fake_news/evaluate.py` | `classification_metrics`, `metrics_row`, `confusion_frame`, `plot_confusions`. Shared by every later model. |
| `src/fake_news/data.py` | Added `load_modelling_data(cfg)`: cleaned text + step-4 splits, kept rows only. |
| `tests/test_baseline.py` | 6 tests: the pipeline learns a toy task and keeps `!`, one-letter tokens and bigrams; metrics on a hand-computed example; dummy; chart; data loader drops filtered rows. |
| `notebooks/05_baseline.ipynb` | Dummies, baseline on both splits, the "not de-leaked" check, top features, save (executed). |
| `configs/config.yaml` | New `baseline:` section (TF-IDF and logistic regression settings). |
| `src/fake_news/preprocess.py` | **Fix:** removes domains stored with a space (`nytimes. com`, `pic. twitter. com/…`). See Results, part D. |
| `models/step05_tfidf_logreg_{random,source}.joblib` | The two fitted pipelines (git-ignored). |
| `reports/metrics/step05_baseline.json` | All numbers, per-class details, top features. |
| `reports/figures/step05_confusion_matrices.png` | Confusion matrices (validation). |

### Key lines explained

**The token pattern** (`baseline.py`):

```python
TOKEN_PATTERN = r"\S+"
TfidfVectorizer(token_pattern=TOKEN_PATTERN, lowercase=False, ...)
```

The text was already tokenized in step 3 (tokens separated by spaces), so "a token" is
just "anything between spaces". The default pattern `\b\w\w+\b` would silently drop `!`,
`?` and one-letter tokens like the `t` of `don t`, undoing the step-3 decisions.
`lowercase=False` because the text is already lowercase.

**Explicit solver**:

```python
LogisticRegression(alpha=1.0, solver="lbfgs", max_iter=2000, random_state=seed)
```

`solver="auto"` "may change without a deprecation warning" (scikit-learn docs), so a library
update could silently change results. Writing it out keeps runs reproducible.

**Reading the weights** (`top_coefficients`):

```python
coef = pipe.named_steps["clf"].coef_[0]          # one weight per n-gram
order = np.argsort(coef)                         # most negative ... most positive
```

**The "not de-leaked" check**: raw title + text, put through the **same** `normalize()`
(lowercase, punctuation) but **without** `remove_leakage`, on the **same** rows and split.
So the only difference between the two scores is the de-leaking.

---

## Results (real numbers from this run, validation sets)

### A. Scores

| Model | Evaluated on | Accuracy | Macro-F1 | Precision (fake) | Recall (fake) | ROC-AUC |
|---|---|---|---|---|---|---|
| dummy (always "real") | random val | 0.5617 | 0.3597 | 0.0000 | 0.0000 | 0.5000 |
| dummy (random guesses) | random val | 0.5106 | 0.5020 | 0.4406 | 0.4323 | 0.5020 |
| TF-IDF + logreg | random **train** | 0.9567 | 0.9561 | 0.9447 | 0.9574 | 0.9919 |
| **TF-IDF + logreg** | **random val** | **0.9382** | **0.9373** | 0.9257 | 0.9340 | 0.9837 |
| TF-IDF + logreg | source val | 0.9402 | 0.9383 | 0.9243 | 0.9302 | 0.9836 |
| TF-IDF + logreg, **not de-leaked** | random val | 0.9550 | 0.9543 | 0.9510 | 0.9462 | 0.9917 |

`reports/figures/step05_confusion_matrices.png`. Random split, validation (9,163 articles):

| | pred real | pred fake |
|---|---|---|
| true real | 4,846 (94.2%) | 301 (5.8%) |
| true fake | 265 (6.6%) | 3,751 (93.4%) |

Vocabulary: 866,156 n-grams (random split's training set), 715,028 (source split), 872,376
(not de-leaked). Fitting takes about 20 s.

### B. What the numbers say

- **Well above the floor**: macro-F1 0.937 vs 0.50 for random guessing.
- **Errors are balanced**: 5.8% of real articles flagged as fake, 6.6% of fake ones missed.
- **Small overfitting gap**: 0.956 on train vs 0.937 on validation. The model fits its
  training data only a bit better than new articles; regularization is doing its job.
- **Source split ≈ random split (0.938 vs 0.937)**. That's expected: the source split's
  validation set comes **from the same sources** as its training set. The real
  out-of-source test is the held-out sources, used only at the end.
- **De-leaking cost 1.7 points** of macro-F1 (0.954 → 0.937). The shortcuts were worth
  less than step 2's "74% of articles" suggested, because the model finds other ways
  (style, topics) to identify most of the same sources. In other words, the cleaned score
  is still partly a *source-recognition* score.
- **0.937 is far below the ~0.97–0.99 often published for WELFake**, mainly because we
  removed duplicates (no memorized copies) and fingerprints.

### C. Top features (cleaned model, random split)

| → real | weight | → fake | weight |
|---|---|---|---|
| said | −13.33 | ! | 10.66 |
| said on | −8.34 | via | 8.82 |
| president donald | −7.47 | us | 6.34 |
| u | −7.07 | ? | 6.09 |
| u s | −6.61 | the us | 6.06 |
| mr | −6.54 | watch | 5.92 |
| on | −5.35 | this | 5.90 |
| said in | −5.33 | 2016 | 5.88 |
| breitbart | −5.31 | hillary | 5.86 |
| he said | −5.26 | october | 5.37 |
| on friday / friday / thursday / tuesday … | ≈ −5 | just, t, read more, obama, 0, america, below, video, breaking, anti, gop | ≈ 3–5 |

How to read it:

- **Real = wire-service style**: `said`, `said on`, weekdays (`on friday`), `U.S.` (→ `u s`),
  `Mr.`/`Ms.` (NYT house style), `President Donald (Trump)`.
- **Fake = web/opinion style**: `!`, `?`, `watch`, `below`, `video`, `via` (as in "video via
  YouTube"), `this`, `just`, `breaking`, contractions (`t`), and the spelling `US` instead
  of `U.S.`.
- **Topic/time**: `hillary`, `obama`, `2016`, `october`, `november`: the fake class was
  collected mostly around the 2016 election.
- **Leftover source traces**: `breitbart` (−5.31) and `reuters` (−4.13, 23rd) as words in the
  text ("told Reuters", "for Breitbart News"). Step 3 decided to keep those as content. Step 7
  will measure how much they matter.

Without de-leaking, the top features are pure fingerprints: `reuters` (−16.5),
`breitbart`, `on twitter`, `follow`, `washington reuters`, `york times` → real, and `via`,
`video`, `image`, `featured image`, `getty`, `twitter com` → fake.

### D. A missed fingerprint, found by reading the weights

The first run had `pic twitter` (−4.73) and `pic` (−4.33) among the top **real** features,
although step 3 removes `pic.twitter.com` links. The cause: the real-class scrapers (NYT,
Breitbart) stored every domain **with a space**: `nytimes. com`, `breitbart. com`,
`pic. twitter. com/…`. That's 1,194 real articles vs 12 fake ones, and the URL pattern only
matched the unspaced form (which is the fake sites' format).

I added a `_SPACED_DOMAIN` pattern to `preprocess.py` (+1 test) and re-ran steps 3, 4 and 5.
The splits did not change. Macro-F1 went from 0.9394 to **0.9373**: that was the shortcut's
contribution. Reading the top weights is a cheap and effective leakage detector. Step 7 does
it systematically.

---

## Decisions (this step)

| Choice | Why | Rejected |
|---|---|---|
| TF-IDF on unigrams + bigrams, `min_df=3`, `max_df=0.95`, `sublinear_tf` | Standard strong text baseline; bigrams catch `said on`, `don t`, `new york` | Unigrams only (weaker); character n-grams (step 6 option) |
| Token pattern `\S+`, no lowercasing in the vectorizer | Keep the step-3 tokenization exactly (`!`, `?`, one-letter tokens) | sklearn's default pattern (drops them) |
| Logistic regression, `alpha=1.0`, `lbfgs` written out | Explainable weights, fast; explicit solver for reproducibility | `solver="auto"`; Naive Bayes / SVM (step 6 candidates) |
| Evaluate on validation only | Test sets are used once, at the end | Peeking at test "just to see" |
| Main metric: macro-F1 (+ per-class precision/recall, ROC-AUC) | Classes are 56/44; both kinds of error matter | Accuracy alone |
| Report a "not de-leaked" model | Measures what the cleaning removed, on identical rows | — |
| Fix the spaced-domain leak at the source (step 3) and re-run | A fingerprint must be removed in cleaning, not worked around in modelling | Dropping the feature from the vectorizer only |

---

## Limits, and what industry uses today

- Bag-of-words ignores order and meaning: "not true" and "true" share a token.
  Transformers (step 8) read context.
- The weights show **what** the model uses, not **why** it's right: `said` is a style
  marker of wire services, not evidence of truth.
- Validation scores here are **in-distribution**. The held-out source test is the honest
  number, and it comes at the end.
- **Industry practice:** TF-IDF + a linear model is still the standard first baseline for
  text classification: fast, cheap, explainable, and often hard to beat by much on topical
  tasks. Teams usually compare it with a fine-tuned transformer (e.g. DeBERTa, RoBERTa) and
  with zero-shot large language models, and check calibration (are 0.9 probabilities right
  90% of the time?) before deployment.

---

## Check your understanding

1. Why does the "always real" dummy have accuracy 0.56 but macro-F1 0.36?
2. The source split's validation score (0.938) is the same as the random split's (0.937).
   Does that mean the model generalizes to new sources?
3. Why is `said` the strongest "real" feature, and is that a problem?
4. Why use the same `normalize()` for the "not de-leaked" model?

<details>
<summary>Answers</summary>

1. It's right on every real article (56% of the data) and wrong on every fake one. Its F1 is
   0.72 for real and 0 for fake, so the average is 0.36. Macro-F1 exposes a model that
   ignores one class.
2. No. Its validation articles come from the same sources as its training articles. Only
   the held-out sources (the source test set) answer that question.
3. Wire services (Reuters, which is ~60% of the real class) attribute almost every sentence:
   "X said on Tuesday". It's a genuine style difference, not a tag, so we keep it. But it
   means the model partly learns "sounds like a wire service" rather than "is accurate".
   That limits how it would do on, say, a careful blog post, or on fake news written in wire
   style.
4. So the only difference between the two models is the de-leaking. If the raw text were also
   left in mixed case with punctuation, the gap would mix two effects and we couldn't tell
   which one caused it.

</details>

---

## Exercise

In the notebook, after section 2:

1. Use `pipe.predict_proba(Xva)[:, 1]` to find the **5 real articles with the highest fake
   probability** (the model's most confident mistakes). Print their `title_clean` and the
   first 300 characters.
2. What do they have in common (topic, tone, source group from `data["source_group"]`)?
3. Write 2–3 sentences: are these model errors, label errors, or neither?
