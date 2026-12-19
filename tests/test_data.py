"""Tests for fake_news.data."""

from pathlib import Path

import pandas as pd

from fake_news.data import ROW_ID_COLUMN, load_raw


def test_load_raw_renames_index_column(tmp_path: Path) -> None:
    csv = tmp_path / "mini.csv"
    pd.DataFrame(
        {"title": ["a", "b"], "text": ["x", "y"], "label": [0, 1]}
    ).to_csv(csv)  # to_csv writes the unnamed index column, like the raw file
    df = load_raw(path=csv)
    assert list(df.columns) == [ROW_ID_COLUMN, "title", "text", "label"]
    assert df[ROW_ID_COLUMN].tolist() == [0, 1]


def test_load_raw_does_not_modify_file(tmp_path: Path) -> None:
    csv = tmp_path / "mini.csv"
    pd.DataFrame({"title": ["a"], "text": ["x"], "label": [0]}).to_csv(csv)
    before = csv.read_bytes()
    load_raw(path=csv)
    assert csv.read_bytes() == before
