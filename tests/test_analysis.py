"""Tests for fake_news.analysis."""

import numpy as np
import pandas as pd
import pytest

from fake_news import analysis as an
from fake_news import experiments as ex

REAL = ["officials say the talks continue", "the minister say on tuesday",
        "the court rule on the case", "the senate vote on the bill"] * 5
FAKE = ["you won t believe this !", "shocking truth via twitter !",
        "wow ! liberals are furious ?", "watch this insane video !"] * 5


@pytest.fixture
def pipe():
    p = ex.build_pipeline("word 1-2", "logreg", alpha=0.1)
    p.named_steps["features"].min_df = 1
    return p.fit(REAL + FAKE, [0] * 20 + [1] * 20)


def test_top_features_signs(pipe) -> None:
    t = an.top_features(pipe, n=3)
    assert "!" in t["toward_1"].tolist()
    assert (t["weight_0"] < 0).all() and (t["weight_1"] > 0).all()


def test_ngram_mask_whole_tokens() -> None:
    names = ["say", "he say", "essay", "read more", "to read more", "read moreover", "0 0", "10 0"]
    m = an.ngram_mask(names, tokens=["say"], phrases=["read more", "0 0"])
    assert m.tolist() == [True, True, False, True, True, False, True, False]


def test_group_mask_known_groups() -> None:
    names = np.array(["via", "on tuesday", "!", "hillary s", "the cat"])
    assert an.group_mask(names, "source traces").tolist() == [True, False, False, False, False]
    assert an.group_mask(names, "wire style").tolist() == [False, True, False, False, False]
    assert an.group_mask(names, "web style").tolist() == [False, False, True, False, False]
    assert an.group_mask(names, "topic and time").tolist() == [False, False, False, True, False]


def test_explain_contributions_add_up(pipe) -> None:
    text = "watch this insane video !"
    e = an.explain(pipe, text, n=50)
    score = pipe.decision_function([text])[0]
    assert e["contribution"].sum() + pipe[-1].intercept_[0] == pytest.approx(score, abs=1e-3)


def test_error_rates_and_confident_errors() -> None:
    frame = pd.DataFrame({"g": ["a", "a", "b", "b"]})
    y = pd.Series([0, 1, 0, 1])
    t = an.error_rates(frame, "g", y, [1, 1, 0, 0])
    assert t.loc["a", "errors"] == 1 and t.loc["b", "error rate"] == 0.5
    ce = an.confident_errors(frame, y, [2.0, 1.0, -1.0, -3.0], n=1)
    assert ce["false_positives"].index.tolist() == [0]
    assert ce["false_negatives"].index.tolist() == [3]
