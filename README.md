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

More rows are added as the steps are completed.

## Dataset

- **Name:** WELFake (`data/raw/WELFake_Dataset.csv`, 72,134 rows)
- **Columns:** an unnamed row-number column (loaded as `row_id`), `title`, `text`, `label` (0/1).
  There are no subject, date or source columns.
- **Language:** English (99.08% of non-blank texts, according to langdetect)
- **Balance:** label 0: 35,028 (48.56%), label 1: 37,106 (51.44%)
- **Source & licence:** *to be confirmed with the project owner*
- **Label meaning:** *to be confirmed with the project owner*. The data suggests 0 = real,
  1 = fake (see docs/step_01_data_exploration.md).

## Results

No models trained yet.

| Model | Split | Accuracy | F1 (macro) |
|-------|-------|----------|------------|
| –     | –     | –        | –          |

## Documentation

- [docs/decisions.md](docs/decisions.md): log of every important choice
- [docs/glossary.md](docs/glossary.md): NLP/ML terms
