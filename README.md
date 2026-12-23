# Fake News Detection: an NLP learning project

A fake news classifier built step by step, from data inspection to a fine-tuned
transformer. Every step is explained in `docs/`.

> **Important.** A fake news classifier learns patterns of **style, source and topic**
> in *this* dataset. It does **not** check facts and cannot decide what is true.
> A high score means the model has learned to tell apart the two groups of articles
> in this dataset. It does not mean it can spot lies.

## Project structure

```
fake_news/
├── configs/config.yaml     # seed, paths, column names, model parameters
├── data/
│   ├── raw/                # original dataset: never modified
│   ├── interim/            # temporary intermediate files
│   └── processed/          # cleaned data and split indices
├── docs/                   # one doc per step + decisions log + glossary
├── models/                 # saved models (not committed)
├── notebooks/              # explain and run the code from src/
├── reports/
│   ├── figures/            # charts
│   └── metrics/            # metric files (JSON/CSV)
├── src/fake_news/          # reusable package (added module by module)
├── tests/                  # pytest tests
├── pyproject.toml          # package definition + pytest settings
└── requirements.txt        # pinned dependencies
```

## Installation

### Local (macOS / Linux)

```bash
cd fake_news
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .              # makes `import fake_news` work everywhere
python -m ipykernel install --user --name fake-news   # Jupyter kernel
pytest                        # should print "passed"
```

### Google Colab

```python
# In the first cell (after uploading or cloning the project folder):
%cd /content/fake_news
!pip install -q -r requirements.txt
!pip install -q -e .
```

Colab already has most of these libraries installed. Installing the pinned versions
keeps your results the same as on your laptop. Restart the runtime once after installing.

## How to run

| Step | Notebook | Doc |
|------|----------|-----|
| 0. Setup | – | [docs/step_00_setup.md](docs/step_00_setup.md) |
| 1. Data inspection | `notebooks/01_data_exploration.ipynb` | [docs/step_01_data_exploration.md](docs/step_01_data_exploration.md) |
| 2. Leakage audit | `notebooks/02_leakage_audit.ipynb` | [docs/step_02_leakage_audit.md](docs/step_02_leakage_audit.md) |
| 3. Cleaning & preprocessing | `notebooks/03_cleaning.ipynb` | [docs/step_03_cleaning.md](docs/step_03_cleaning.md) |
| 4. Row filtering & splits | `notebooks/04_split.ipynb` | [docs/step_04_split.md](docs/step_04_split.md) |
| 5. Baseline (TF-IDF + logistic regression) | `notebooks/05_baseline.ipynb` | [docs/step_05_baseline.md](docs/step_05_baseline.md) |
| 6. Model selection | `notebooks/06_model_selection.ipynb` | [docs/step_06_model_selection.md](docs/step_06_model_selection.md) |
| 7. Error analysis & feature inspection | `notebooks/07_error_analysis.ipynb` | [docs/step_07_error_analysis.md](docs/step_07_error_analysis.md) |
| 8. Transformer (Google Colab) | `notebooks/08_transformer.ipynb` | [docs/step_08_transformer.md](docs/step_08_transformer.md) |
| 9. Prediction script | `python -m fake_news.predict` | [docs/step_09_prediction.md](docs/step_09_prediction.md) |
| 10. Final test evaluation | `notebooks/10_final_test.ipynb` | [docs/step_10_final_test.md](docs/step_10_final_test.md) |

Step 8 (transformer) code is ready, but its Colab run is not done yet, so it is not in the results.

## Dataset

- **Name:** WELFake (`data/raw/WELFake_Dataset.csv`, 72,134 rows)
- **Columns:** an unnamed row-number column (loaded as `row_id`), `title`, `text`, `label` (0/1).
  There are no subject, date or source columns.
- **Language:** English (99.08% of non-blank texts, according to langdetect)
- **Balance:** label 0: 35,028 (48.56%), label 1: 37,106 (51.44%)
- **Source:** Kaggle. Originally published by Verma et al., "WELFake: Word Embedding
  over Linguistic Features for Fake News Detection", *IEEE Transactions on
  Computational Social Systems*, 2021. It merges four earlier datasets (Kaggle,
  McIntire, Reuters, BuzzFeed Political).
- **Licence:** *to be confirmed (check the Kaggle page you downloaded it from)*
- **Label meaning:** **0 = real, 1 = fake** (confirmed from the data. This is the
  opposite of the description often published with the dataset; see docs/step_01).
- **Known issue:** labels come from the *source website*, not from fact-checking each
  article. 14 source/format shortcuts alone label 74.40% of articles with 99.95%
  accuracy (docs/step_02_leakage_audit.md).

## Results

### Final test results (step 10, used once)

Main metric: macro-F1, with 95% bootstrap intervals over near-duplicate groups.

| Model | Test set | Macro-F1 | ROC-AUC | Recall real / fake |
|-------|----------|----------|---------|--------------------|
| **Linear SVM (chosen)** | random (same outlets as training) | **0.9538** [0.9495, 0.9578] | 0.9914 | 0.955 / 0.953 |
| TF-IDF + logistic regression (step 5) | random | 0.9269 [0.9212, 0.9324] | 0.9810 | 0.929 / 0.927 |
| **Linear SVM (chosen)** | source (NYT, Breitbart, Getty-image sites: unseen outlets) | **0.8282** [0.8228, 0.8337] | 0.9170 | 0.754 / 0.903 |
| TF-IDF + logistic regression (step 5) | source | 0.7856 [0.7795, 0.7921] | 0.8750 | 0.664 / 0.911 |

The random test is only 0.005 below validation, so the choices were not overfitted. On unseen outlets
the score drops by 13 points, and real Breitbart articles are misclassified 46% of the time: the model
learned outlet **style**, not truth.

### Validation results (steps 5–7)

Main metric: macro-F1.

| Model | Split | Accuracy | F1 (macro) |
|-------|-------|----------|------------|
| Dummy (always "real") | random val | 0.5617 | 0.3597 |
| TF-IDF + logistic regression (step 5) | random val | 0.9382 | 0.9373 |
| TF-IDF + logistic regression (step 5) | source val (same sources as train) | 0.9402 | 0.9383 |
| *Same model without de-leaking (reference only)* | random val | 0.9550 | 0.9543 |
| **Linear SVM, word 1-2, lemmatized, alpha 0.1 (step 6, chosen)** | random val | 0.9592 | 0.9586 |

Cross-source validation (step 6: trained on Reuters + "other" fake, validated on unseen outlets):
the chosen model ranks well (ROC-AUC 0.850) but calls 79% of real articles from unseen outlets
"fake" (macro-F1 0.505). In this dataset, "real vs fake" is largely "which kind of outlet".

Where the chosen model fails (step 7, random validation): 0.4% errors on Reuters and 0.9% on NYT,
but 21.5% on Breitbart and 14.9% on real articles from other outlets. Several confident "errors"
are wire stories re-posted by "fake" sites (label noise from source-based labelling).

## Predicting on new articles (step 9)

```bash
python -m fake_news.predict train                       # once: saves models/step09_svm_random.joblib
python -m fake_news.predict predict --title "..." --text "..." --explain
python -m fake_news.predict predict --input articles.csv --output predictions.csv
```

Each prediction comes with the SVM score and a margin band. On random validation, articles
outside the margin (`|score| ≥ 1`, 61%) have a 0.2% error rate and those inside have 10.1%.
On unseen outlets the band is much weaker (25% errors outside the margin). See
[docs/step_09_prediction.md](docs/step_09_prediction.md).

## Documentation

- [docs/decisions.md](docs/decisions.md): log of every important choice
- [docs/glossary.md](docs/glossary.md): NLP/ML terms
