# Step 9: Prediction script

## Goal

Turn the chosen model (step 6: linear SVM, word 1-2-grams, lemmatized text, alpha 0.1) into
something you can **use on a new article**: train it once, save it, load it, and score raw
titles and texts from the command line or from Python.

1. Train on the random split's **train** rows and save the model with a *model card*
   (a JSON file that says what the model is and how it scored).
2. Make sure a new article goes through **exactly** the same text steps as the training data.
3. Return a label, a score, a confidence band and warnings, and optionally the words behind
   the score.

The test sets are still not used. The step-8 transformer can be added later, once its Colab
run is done.

> A fake news classifier learns patterns of style, source and topic in *this* dataset.
> It does not check facts. "fake" here means "reads like the articles labelled fake in
> WELFake", and every output says so.

---

## Concepts

### 1. Training/serving skew

A model only works if its inputs at prediction time look like its inputs at training time.
If the training text was de-leaked, lowercased and lemmatized but a new article is not, the
model sees words it never learned (`Reuters`, `running` instead of `run`) and its score is
quietly wrong. No error is raised. This is called **training/serving skew**, and it's one of
the most common bugs in deployed ML.

The fix is to have **one function** for both paths. `prepare_text` calls the same
`clean_title`, `remove_leakage` and `normalize` functions that built the training data, with
the options read from the same `config.yaml`. A unit test and a check on 2,000 real
validation articles confirm that the two paths give the same strings.

### 2. What the SVM score means

A linear SVM gives a **decision value**: `score = bias + Σ weight × feature value`.
`score > 0` means "fake", `score < 0` means "real". It is **not a probability**: a score of 2
doesn't mean "twice as likely" as a score of 1.

The SVM is trained to push examples beyond `|score| = 1`, the **margin**. Articles that end up
inside the margin (`|score| < 1`) are the ones the training data didn't separate cleanly. That
gives an honest confidence band, with no extra calibration step (see Results).

### 3. Saving a model

`joblib.dump` writes the whole fitted pipeline (vocabulary, IDF weights, SVM weights) to one
file. Two things to watch:

- **Versions.** A model pickled with one scikit-learn version may not load, or may behave
  differently, under another. The version is stored in the bundle, and loading warns if it
  differs.
- **Safety.** Loading a pickle can run code. Only load model files you created yourself.

---

## What I did

- `src/fake_news/predict.py`:
  - `prepare_text(title, text, options)`: raw article → model input (same steps as training).
  - `train(cfg)`: build the text, fit `build_chosen_pipeline(cfg)` on `split_random == "train"`,
    score validation, and return a bundle `{pipeline, options, meta}`.
  - `save_model` / `load_model`: joblib file + model card; version check on load.
  - `predict(bundle, titles, texts)`: one row per article (`label`, `label_name`, `score`,
    `confidence`, `warnings`).
  - `input_warnings`: flags empty input, short input (< 50 words) and non-English text.
  - `explain_one`: the features that pushed one score the most (reuses `analysis.explain`, step 7).
  - A command line: `python -m fake_news.predict train | predict`.
- `tests/test_predict.py`: 12 tests on a toy model (no data or saved model needed).

## How to run it

From the project root, with the virtual environment active:

```bash
# 1. Train and save (about 40 s on the laptop)
python -m fake_news.predict train
#   -> models/step09_svm_random.joblib       (not committed: rebuild it with this command)
#   -> reports/metrics/step09_model_card.json

# 2. One article
python -m fake_news.predict predict --title "Senate passes budget bill" --text "WASHINGTON The U.S. Senate on Thursday ..."
python -m fake_news.predict predict --title "..." --text-file article.txt --explain
python -m fake_news.predict predict --text "..." --json

# 3. A CSV of articles (columns `title` and `text`, or name them)
python -m fake_news.predict predict --input articles.csv --output predictions.csv
python -m fake_news.predict predict --input mine.csv --title-col headline --text-col body
```

From Python or a notebook:

```python
from fake_news.predict import load_model, predict, explain_one

bundle = load_model()
predict(bundle, titles=["Senate passes budget bill"], texts=["WASHINGTON The U.S. Senate ..."])
explain_one(bundle, "Senate passes budget bill", "WASHINGTON The U.S. Senate ...")
```

Example output:

```
prediction: real  (score -1.367, outside margin)
Style/source classifier trained on WELFake: it does not check facts. ...

words that pushed the score most (contribution = weight x TF-IDF value):
    feature  contribution toward
        say       -0.2384   real
   thursday       -0.1553   real
on thursday       -0.1419   real
     senate       -0.1054   real
  september        0.0809   fake
...
```

The top "real" features are wire-service style (`say`, `on thursday`, `u s`), the same
pattern step 7 found. A made-up article written in Reuters style would also be called
"real".

---

## Results (validation, random split)

| Check | Result |
|---|---|
| Validation macro-F1 / accuracy / ROC-AUC | **0.9586** / 0.9592 / 0.9923 (same as step 6) |
| Recall real / fake | 0.9596 / 0.9587 |
| Raw article → `prepare_text` vs training text (2,000 val articles) | **2,000 / 2,000 identical** |
| Speed | ≈ 3.5 ms per article (including the language check); training ≈ 40 s |
| Model size | 15 MB, 797,200 features |

**The margin is a useful confidence band** (all 9,163 validation articles):

| | Share of articles | Error rate |
|---|---|---|
| Outside the margin (score ≤ −1 or ≥ +1) | 61.0% | **0.21%** |
| Inside the margin (score between −1 and +1) | 39.0% | **10.1%** |

96.8% of all validation errors are inside the margin. If you use this model, treat
"inside margin" as "no strong opinion".

Careful: these numbers come from the **random** validation set, i.e. the same outlets as
in training. On the step-6 cross-source setting (same model settings, trained on Reuters +
"other" fake, scored on 9,054 articles from unseen outlets) the band is much weaker:

| Cross-source (X) | Share of articles | Error rate |
|---|---|---|
| Outside the margin | 45.4% | **25.1%** |
| Inside the margin | 54.5% | 60.0% |

On new outlets, 1,032 errors (a quarter of all errors) are "outside margin". The band tells you
how sure the model is, not whether it's right on a new kind of source.

---

## Decisions (this step)

| Choice | Why | Rejected |
|---|---|---|
| Train on `split_random == "train"` only | The saved model is exactly the one validated in steps 6–7, so its scores apply; test stays unused | Train + val (slightly more data, but no score for the saved model until the test step) |
| One `prepare_text` for training and prediction, checked on 2,000 real articles | Prevents training/serving skew | Re-implementing the cleaning in the script |
| Report the raw SVM score + a margin band, not a probability | Honest and free; the band separates 0.2% from 10% error rates | Calibrating probabilities (`CalibratedClassifierCV`): another fit, and calibration done on the same outlets would look better than it is |
| Warn on empty, short (< 50 words) and non-English input; still predict | The model saw long English articles only; a warning is more useful than a refusal | Refusing those inputs |
| Disclaimer printed with every prediction | The output is easily read as "this article is false" | Mentioning it only in the docs |
| `python -m fake_news.predict` | Works as soon as the package is installed; no extra setup | A console entry point in `pyproject.toml` (needs a reinstall; easy to add later) |
| Model file not committed; model card committed | 15 MB binary, rebuilt in 40 s; the card records what it was | Committing the joblib file |

---

## Limits, and what industry uses today

- The model is a **style/source** classifier for 2016–2017-era US news outlets in WELFake. New
  outlets, new topics or later years will lower its accuracy (step 6 cross-source result), and
  nothing in the output detects that.
- The language check uses `langdetect`, which can be wrong on short texts.
- **Industry practice:** models are served behind an API (FastAPI, BentoML, a cloud endpoint),
  with the preprocessing inside the saved pipeline or a shared feature library, a model
  registry (MLflow) storing the model card and metrics, input checks, and **monitoring**
  for drift (when incoming data stops looking like the training data). Probabilities are
  calibrated on held-out data when decisions depend on thresholds. Fact-checking systems
  retrieve evidence and verify claims instead of judging style.

---

## Check your understanding

1. What would happen if `predict` lowercased the text but skipped `remove_leakage`?
2. An article scores +0.4. What label does it get, and how much should you trust it?
3. Why is the model trained on the train rows only, not train + validation?

<details>
<summary>Answers</summary>

1. Leakage traces like `(Reuters)` datelines, `Getty Images` credits and URLs would reach the
   vectorizer. The model was trained without them, so terms it barely knows would show up
   (or in-vocabulary pieces like `reuters` would push the score towards "real"). No error,
   just quietly skewed scores: training/serving skew.
2. "fake", inside the margin. On validation, about 1 in 10 such articles is misclassified,
   against 1 in 500 outside the margin. And on an outlet not in WELFake it could be worse.
3. So the saved model is the very model whose validation scores we report. Adding validation
   rows would change the model, and its only remaining honest score would be the test set,
   which is reserved for the final step.

</details>

---

## Exercise

1. Write a short article in Reuters style about a made-up event and score it with
   `--explain`. Then rewrite it with ALL-CAPS words and `!!`. How far does the score move,
   and which features moved it?
2. Using `predict` on the validation rows (raw title and text from `load_raw`), plot the
   error rate per `|score|` bin (0–0.5, 0.5–1, 1–1.5, ...). Where does it fall below 1%?
3. Add a `--threshold` option that labels an article "uncertain" when `|score|` is below it.
