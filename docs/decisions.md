# Decisions log

Every important choice, in order. Newest at the bottom.

| Date | Step | Choice | Reason |
|------|------|--------|--------|
| 2026-12-19 | 0 | Use the existing folder `fake_news/` as the project root instead of creating a `fake-news-nlp/` subfolder | The dataset and your files are already here, and a nested folder would just add one more `cd`. |
| 2026-12-19 | 0 | "src layout": code in `src/fake_news/`, installed with `pip install -e .` | Notebooks and tests import the same code, and the import only works through the installed package, so you can't accidentally import a stale copy. |
| 2026-12-19 | 0 | Create package modules only when their step needs them (only `__init__.py` and `config.py` for now) | Empty placeholder files carry no information and make the tree look more finished than it is. Each module arrives with its tests and its doc. |
| 2026-12-19 | 0 | One `seed: 42` in `configs/config.yaml`, applied with `set_seed()` and passed as `random_state` to scikit-learn | One source of truth for randomness makes results reproducible. 42 is just a convention, and any fixed number works. |
| 2026-12-19 | 0 | Config as YAML + a small frozen dataclass (`Config`), not Hydra/OmegaConf | The project is small. YAML + PyYAML is enough to learn the idea without an extra framework. |
| 2026-12-19 | 0 | Pin exact versions (`==`) in requirements.txt | Different library versions can give slightly different results (e.g. default solver changes in scikit-learn). |
| 2026-12-19 | 0 | Raw data, generated data and models are git-ignored | They are large and can be re-downloaded or rebuilt. Git is for code and docs. |
| 2026-12-19 | 1 | Moved `WELFake_Dataset.csv` from the project root into `data/raw/` (checksum identical before and after) | The config and the "raw is read-only" rule expect raw data in `data/raw/`. The file content was not changed. |
| 2026-12-19 | 1 | Rename the unnamed first column to `row_id` when loading (in memory only) | It is a 0..n-1 row number. Kept as a stable ID for tracing and for split indices, never as a feature. |
| 2026-12-19 | 1 | Count blank strings as "no usable text" alongside NaN | 744 blank texts vs 39 NaN. |
| 2026-12-19 | 1 | Treat the dataset as English | langdetect: 99.08% of non-blank texts are English. Non-English texts (mostly label 1) are flagged for step 2. |
| 2026-12-19 | 1 | Refer to labels as "label 0 / label 1" until the owner confirms their meaning | The data suggests 0 = real, 1 = fake, but the commonly published description says the opposite. |
| 2026-12-19 | 1 | Added `src/fake_news/eda.py` (not in the target structure) | Keeps exploration helpers separate from loading (`data.py`) and cleaning (`preprocess.py`). |
