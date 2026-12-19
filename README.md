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

More rows are added as the steps are completed.

## Dataset

- **Name:** WELFake (`WELFake_Dataset.csv`)
- **Columns (from the CSV header):** an unnamed index column, `title`, `text`, `label`
- **Source & licence:** *to be confirmed with the project owner*
- **Label meaning:** *to be confirmed in step 1*

## Results

No models trained yet.

| Model | Split | Accuracy | F1 (macro) |
|-------|-------|----------|------------|
| –     | –     | –        | –          |

## Documentation

- [docs/decisions.md](docs/decisions.md): log of every important choice
- [docs/glossary.md](docs/glossary.md): NLP/ML terms
