"""Tests for fake_news.baseline and fake_news.evaluate."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fake_news import baseline as bl
from fake_news import evaluate as ev
from fake_news.config import Config
from fake_news.data import load_modelling_data

NAMES = {0: "real", 1: "fake"}


@pytest.fixture
def toy() -> pd.DataFrame:
    real = ["the senate voted on the bill", "officials said the talks continue",
            "the minister said on tuesday", "the court ruled on the case"] * 5
    fake = ["you won t believe this !", "shocking truth they hide !",
            "wow ! liberals are furious ?", "this is insane ! share now"] * 5
    return pd.DataFrame({"text": real + fake, "label": [0] * 20 + [1] * 20})


def test_pipeline_learns_and_keeps_punctuation_tokens(toy: pd.DataFrame) -> None:
    pipe = bl.build_tfidf_logreg({"ngram_range": [1, 2], "min_df": 1}, {"alpha": 0.1})
    pipe.fit(toy["text"], toy["label"])
    assert (pipe.predict(toy["text"]) == toy["label"]).all()
    vocab = pipe.named_steps["tfidf"].vocabulary_
    assert "!" in vocab and "t" in vocab and "won t" in vocab  # 1-char tokens and bigrams kept
    top = bl.top_coefficients(pipe, n=3)
    assert "!" in top["toward_1"].tolist()
    assert (top["weight_1"] > 0).all() and (top["weight_0"] < 0).all()


def test_dummy_most_frequent(toy: pd.DataFrame) -> None:
    y = pd.Series([0, 0, 0, 1])
    d = bl.build_dummy("most_frequent").fit(np.zeros((4, 1)), y)
    assert (d.predict(np.zeros((3, 1))) == 0).all()


def test_classification_metrics_known_values() -> None:
    y_true = [0, 0, 0, 1, 1]
    y_pred = [0, 0, 1, 1, 0]
    m = ev.classification_metrics(y_true, y_pred, [0.1, 0.2, 0.6, 0.9, 0.4], NAMES)
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["per_class"]["fake"]["precision"] == pytest.approx(0.5)
    assert m["per_class"]["fake"]["recall"] == pytest.approx(0.5)
    assert m["per_class"]["real"]["f1"] == pytest.approx(2 / 3)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.5) / 2)
    assert m["confusion"] == [[2, 1], [1, 1]]
    assert m["roc_auc"] == pytest.approx(5 / 6)
    row = ev.metrics_row("m", "val", m, "fake")
    assert row["recall (fake)"] == 0.5
    assert ev.confusion_frame(m, NAMES).loc["true real", "pred fake"] == 1


def test_metrics_without_scores() -> None:
    assert ev.classification_metrics([0, 1], [0, 1], None, NAMES)["roc_auc"] is None


def test_plot_confusions(tmp_path: Path) -> None:
    m = ev.classification_metrics([0, 1, 1], [0, 1, 0], None, NAMES)
    p = ev.plot_confusions({"a": ev.confusion_frame(m, NAMES)}, tmp_path / "c.png")
    assert p.is_file()


def test_load_modelling_data_keeps_only_kept_rows(tmp_path: Path) -> None:
    pd.DataFrame({"row_id": [0, 1, 2], "label": [0, 1, 1],
                  "content_clean": ["a", "b", "c"]}).to_parquet(tmp_path / "c.parquet")
    pd.DataFrame({"row_id": [0, 1, 2], "label": [0, 1, 1],
                  "drop_reason": ["", "blank_text", ""], "source_group": ["nyt", "", "other"],
                  "split_group": [0, -1, 2],
                  "split_random": ["train", "", "test"], "split_source": ["test", "", "train"],
                  }).to_parquet(tmp_path / "s.parquet")
    cfg = Config(seed=1, root=tmp_path, paths={"processed_dir": tmp_path},
                 raw={"preprocess": {"processed_file": "c.parquet"}},
                 split={"splits_file": "s.parquet"})
    d = load_modelling_data(cfg)
    assert d["row_id"].tolist() == [0, 2]
    assert d.loc[1, "split_random"] == "test" and "drop_reason" not in d.columns
