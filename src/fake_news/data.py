"""Loading the raw dataset.

The raw CSV is never modified: functions here only read it and return a DataFrame.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fake_news.config import Config, load_config

# The raw WELFake CSV starts with an unnamed column that is just the row number.
RAW_INDEX_COLUMN = "Unnamed: 0"
ROW_ID_COLUMN = "row_id"


def load_raw(cfg: Config | None = None, path: str | Path | None = None) -> pd.DataFrame:
    """Read the raw dataset into a DataFrame.

    The unnamed first column (a 0..n-1 row number written by pandas when the file
    was created) is renamed to ``row_id`` so every article keeps a stable ID that
    points back to its line in the raw file.

    Args:
        cfg: Project config. Loaded from configs/config.yaml if not given.
        path: Optional explicit CSV path (mainly for tests). Overrides the config.

    Returns:
        DataFrame with columns ``row_id``, title, text and label (names from the config).
    """
    cfg = cfg or load_config()
    csv_path = Path(path) if path is not None else cfg.raw_data_file
    df = pd.read_csv(csv_path)
    if RAW_INDEX_COLUMN in df.columns:
        df = df.rename(columns={RAW_INDEX_COLUMN: ROW_ID_COLUMN})
    return df
