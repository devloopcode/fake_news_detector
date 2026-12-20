"""Tests for fake_news.eda."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fake_news import eda


@pytest.fixture
def toy() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_id": [0, 1, 2, 3, 4, 5],
            "title": ["t1", "t2", None, "t4", "t1", "t6"],
            "text": [
                "the cat sat",
                "same text",
                "same text",  # duplicate with the other label -> conflict
                "   ",  # blank
                "the cat sat",  # exact duplicate of row 0 (same title, same label)
                np.nan,
            ],
            "label": [0, 0, 1, 1, 0, 1],
        }
    )


def test_missing_report_counts_nan_and_blank(toy: pd.DataFrame) -> None:
    rep = eda.missing_report(toy)
    assert rep.loc["text", "n_missing"] == 1
    assert rep.loc["text", "n_blank"] == 1
    assert rep.loc["title", "n_missing"] == 1
    assert rep.loc["label", "n_blank"] == 0


def test_label_balance(toy: pd.DataFrame) -> None:
    bal = eda.label_balance(toy)
    assert bal["count"].tolist() == [3, 3]
    assert bal["pct"].sum() == pytest.approx(100)


def test_duplicate_report(toy: pd.DataFrame) -> None:
    rep = eda.duplicate_report(toy)
    assert rep["dup_rows_title_text"] == 1  # row 4
    assert rep["dup_rows_text"] == 2  # rows 2 and 4 (blank and NaN excluded)
    assert rep["unique_texts_duplicated"] == 2
    assert rep["texts_with_both_labels"] == 1  # "same text"
    assert rep["rows_with_conflicting_text"] == 2


def test_add_length_columns(toy: pd.DataFrame) -> None:
    out = eda.add_length_columns(toy)
    assert out.loc[0, "text_words"] == 3
    assert out.loc[0, "text_chars"] == len("the cat sat")
    assert out.loc[5, "text_words"] == 0  # NaN -> 0
    assert out.loc[3, "text_words"] == 0  # blank -> 0
    assert "text_words" not in toy.columns  # input not modified


def test_detect_languages_handles_blank_and_english() -> None:
    texts = pd.Series(
        ["This is a long enough English sentence about politics and the economy.", "", None]
    )
    langs = eda.detect_languages(texts)
    assert langs.tolist() == ["en", "unknown", "unknown"]


def test_sample_excerpts_shortens_and_balances(toy: pd.DataFrame) -> None:
    ex = eda.sample_excerpts(toy, n=2, seed=0, max_chars=5)
    assert ex["label"].value_counts().tolist() == [2, 2]
    assert ex["text"].str.len().max() <= 5


def test_plots_write_files(toy: pd.DataFrame, tmp_path: Path) -> None:
    p1 = eda.plot_label_balance(eda.label_balance(toy), tmp_path / "bal.png")
    df = eda.add_length_columns(toy)
    p2 = eda.plot_length_hist(df, "text_words", tmp_path / "len.png", "t", "words")
    assert p1.is_file() and p2.is_file()


def test_plot_bar(tmp_path: Path) -> None:
    p = eda.plot_bar(pd.Series({"a": 3, "b": 5}), tmp_path / "bar.png", "t", "x", "y")
    assert p.is_file()
