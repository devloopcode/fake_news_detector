# Step 0: Project setup

## Goal

Build a project skeleton where code, data, experiments and docs each have their own
place, so every later step is **reproducible** and easy to follow. No data is touched yet.

---

## Concepts

### 1. Separating `src/`, `notebooks/` and `data/`

**What it is.** Reusable code (functions, classes) lives in a Python package
(`src/fake_news/`). Notebooks only *call* that code and explain the results.
Data lives in `data/`, split by how "finished" it is.

**Why it matters.** Code inside notebooks gets copy-pasted, run out of order and is hard
to test. A function in a `.py` file can be imported by every notebook, tested with
pytest, and reused later in a prediction script (step 10).

**Tiny example.**

```python
# Bad: function defined inside notebook 03, then copy-pasted into notebook 05
def clean(text): ...

# Good: defined once in src/fake_news/preprocess.py, used everywhere
from fake_news.preprocess import clean
```

### 2. Raw / interim / processed data

**What it is.** Three data folders:

- `raw/`: the original files exactly as downloaded. **Read-only.**
- `interim/`: temporary intermediate files you may throw away.
- `processed/`: final, cleaned data ready for modelling (plus split indices).

**Why it matters.** If you never edit `raw/`, you can always rebuild everything from
scratch by rerunning the code. If you overwrite the raw file with a "cleaned" version,
you can't undo a cleaning mistake.

### 3. Reproducibility and random seeds

**What it is.** Many steps use randomness: shuffling, train/test splits, weight
initialisation in neural networks. A **seed** fixes the starting point of the random
number generator so the "random" choices are the same every run.

**Why it matters.** Without a seed, your accuracy might be 0.94 today and 0.93 tomorrow
for no real reason, and you can't tell whether a change actually helped.

**Tiny example.**

```python
import numpy as np
np.random.seed(42); print(np.random.rand())   # 0.3745401188473625
np.random.seed(42); print(np.random.rand())   # 0.3745401188473625 again
```

**Gotcha:** scikit-learn does **not** use a global seed reliably. You must pass
`random_state=cfg.seed` to things like `train_test_split` or `LogisticRegression`.
We'll do that in every step.

### 4. Configuration files

**What it is.** Settings such as paths, seed, column names and model hyperparameters
live in `configs/config.yaml` instead of being typed directly into code.

**Why it matters.** You change a setting in one place, and every notebook and script
picks it up. It also documents which settings produced a result.

**Tiny example.**

```yaml
seed: 42
paths:
  raw_dir: data/raw
```

```python
cfg = load_config()
cfg.seed               # 42
cfg.paths["raw_dir"]   # PosixPath('/Users/.../fake_news/data/raw')
```

### 5. Virtual environments and pinned dependencies

**What it is.** A virtual environment (`.venv/`) is a private copy of Python for one
project. `requirements.txt` lists the exact package versions (`pandas==3.1.2`).

**Why it matters.** Two projects can need different versions of the same library. Exact
versions also matter for results: library defaults sometimes change between releases.

### 6. Tests with pytest

**What it is.** Small functions starting with `test_` that check your code with `assert`.
Run them all with `pytest`.

**Why it matters.** When you change a cleaning function in step 3, tests tell you right
away if you broke something that step 6 depends on. A **smoke test** is the simplest kind:
it checks that the package can be imported at all.

---

## What I did

| File | Purpose |
|------|---------|
| `configs/config.yaml` | Seed (42), folder paths, raw file name, column names, split sizes. |
| `src/fake_news/__init__.py` | Makes `fake_news` a package. Defines `__version__`. |
| `src/fake_news/config.py` | `find_project_root()`, `Config` dataclass, `load_config()`, `set_seed()`. |
| `tests/test_smoke.py` | Checks that the package and core libraries import. |
| `tests/test_config.py` | Checks config loading, path resolution, custom config files, and that `set_seed` makes random numbers repeatable. |
| `pyproject.toml` | Declares the package (src layout) and pytest settings. |
| `requirements.txt` | Pinned versions of numpy, pandas, scikit-learn, scipy, matplotlib, PyYAML, jupyter, ipykernel, pytest. |
| `.gitignore` | Ignores venvs, caches, data files, models, `.DS_Store`, `.ipynb_checkpoints`. |
| `README.md`, `docs/decisions.md`, `docs/glossary.md` | Living documentation. |
| `data/{raw,interim,processed}/`, `models/`, `notebooks/`, `reports/{figures,metrics}/` | Empty folders, each with a `.gitkeep` so git keeps the folder. |

### How the key lines in `config.py` work

```python
def find_project_root(start=None):
    current = (start or Path(__file__)).resolve()
    for folder in [current, *current.parents]:
        if (folder / "pyproject.toml").is_file():
            return folder
```

`Path(__file__)` is the location of `config.py` itself. We walk up the parent folders
until we find `pyproject.toml`, which marks the project root. That way
`load_config()` works whether you run a notebook from `notebooks/`, a script from the
root, or pytest. Relative paths like `"../data/raw"` would break depending on the folder.

```python
paths[key] = root / value if key.endswith("_dir") else value
```

Folder entries (`raw_dir`, `models_dir`, …) become absolute paths, while plain file
names (`raw_file`) stay strings.

```python
@dataclass(frozen=True)
class Config: ...
```

`frozen=True` makes the config read-only after loading, so no notebook can accidentally
change `cfg.seed` halfway through.

```python
def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
```

This seeds Python and NumPy, plus PyTorch if it's installed (we'll need it in step 9).
We don't install PyTorch yet: it's large and not needed until then.

### `pip install -e .`, explained

`-e` means *editable*: Python imports the package straight from `src/`, so edits to
`src/fake_news/*.py` are picked up without reinstalling. (In a running Jupyter kernel,
restart the kernel or use `%load_ext autoreload` + `%autoreload 2`.)
`pyproject.toml` also sets `pythonpath = ["src"]` for pytest, so tests work even
before installing.

---

## Results

No data was used in this step. Test run:

```
6 passed in 17.65s
```

(Run with Python 3.13.7 and the pinned versions in `requirements.txt`.)

---

## Decisions

| Choice | Why | Rejected alternatives |
|--------|-----|----------------------|
| Use the current `fake_news/` folder as root | Your data and files are already here | Creating `fake-news-nlp/` inside it: one more level for nothing |
| src layout + editable install | Same code for notebooks, tests and CLI. Avoids "works only from this folder" import bugs | Putting the package next to notebooks, or adding `sys.path.append("..")` to every notebook (fragile) |
| Add modules only in the step that needs them | Each file arrives with real code, tests and a doc | Creating 7 empty files now |
| YAML + dataclass for config | Simple and readable, enough for this size | Hydra / OmegaConf (powerful but a lot to learn at once). Python constants file (mixes settings with code) |
| Pin exact versions | Reproducible results | `>=` ranges (convenient, but a future release can change results) |
| No PyTorch / transformers yet | Big downloads, only needed in optional step 9 | Installing everything up front |

---

## Limits, and what industry uses today

- **Seeds don't guarantee identical results everywhere.** GPU operations and
  different CPU/BLAS libraries can still produce tiny differences. Exact
  reproducibility across machines needs the same hardware/library stack too.
- **requirements.txt doesn't pin sub-dependencies.** Industry often uses lock files
  (`uv lock`, `poetry.lock`, `pip-tools`) that pin *every* package, or Docker images
  that freeze the whole environment.
- **Configs:** larger teams use **Hydra** or OmegaConf to compose configs and override
  values from the command line (`python train.py model.C=10`).
- **Experiment tracking:** tools like **MLflow** or **Weights & Biases** record each
  run's config, metrics and model files automatically. We use plain files in
  `reports/metrics/` to keep it simple.
- **Data versioning:** **DVC** or similar tools version large datasets alongside git.
- **Tooling:** linters/formatters (`ruff`) and type checkers (`mypy`) usually run
  automatically (pre-commit hooks, CI).

---

## Check your understanding

1. Why do we never write cleaned data back into `data/raw/`?
2. You call `set_seed(42)` and then `train_test_split(X, y)` without `random_state`.
   Is your split reproducible? Why or why not?
3. Why does `find_project_root()` search for `pyproject.toml` instead of using a
   relative path like `"../configs/config.yaml"`?

<details>
<summary>Answers</summary>

1. The raw data is the only copy we can't regenerate. If a cleaning step has a bug and
   we overwrite the raw file, we can't recover the original. Keeping raw read-only
   means the whole pipeline can be rerun from scratch at any time.
2. In practice it usually is, because scikit-learn falls back to NumPy's global random
   state, which `np.random.seed` sets. But it's fragile: any other call that uses that
   global state in between (another split, a shuffle) changes the result. Passing
   `random_state=cfg.seed` explicitly is the reliable way.
3. A relative path is relative to the *current working directory*, which differs
   between a notebook in `notebooks/`, a script run from the root, and pytest.
   Searching upward from the file's own location always finds the same root.

</details>

---

## Exercise

Add a new setting `figure_dpi: 120` under a new `plots:` section in
`configs/config.yaml`. Then:

1. Load the config in a Python shell or notebook and print the value
   (hint: it's in `cfg.raw["plots"]`).
2. Write a test in `tests/test_config.py` that checks the value is a positive integer.
3. Run `pytest` and confirm all tests pass.
