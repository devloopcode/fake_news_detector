"""Tests for fake_news.final."""

import numpy as np
import pytest
from sklearn.metrics import f1_score

from fake_news import final as fi

NAMES = {0: "real", 1: "fake"}


def _toy(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    score = y * 2 - 1 + rng.normal(0, 0.9, n)
    return y, (score > 0).astype(int), score


def test_macro_f1_matches_sklearn() -> None:
    y, pred, _ = _toy()
    assert fi._macro_f1(y, pred) == pytest.approx(f1_score(y, pred, average="macro"))
    assert fi._macro_f1(np.array([0, 0]), np.array([0, 0])) == pytest.approx(0.5)


def test_ci_contains_point_estimate_and_is_reproducible() -> None:
    y, pred, score = _toy()
    a = fi.bootstrap_ci(y, pred, score, n_boot=200, seed=1)
    b = fi.bootstrap_ci(y, pred, score, n_boot=200, seed=1)
    assert a == b
    for m in fi.METRICS:
        lo, hi = a[m]
        assert lo < fi._metric(m, y, pred, score) < hi


def test_group_bootstrap_is_wider_for_duplicated_rows() -> None:
    y, pred, score = _toy(200)
    rep = lambda a: np.repeat(a, 5)  # noqa: E731  every article copied 5 times
    groups = np.repeat(np.arange(200), 5)
    rows = fi.bootstrap_ci(rep(y), rep(pred), rep(score), None, n_boot=300)
    grouped = fi.bootstrap_ci(rep(y), rep(pred), rep(score), groups, n_boot=300)
    width = lambda ci: ci["macro_f1"][1] - ci["macro_f1"][0]  # noqa: E731
    assert width(grouped) > 1.5 * width(rows)


def test_resamples_by_group_keep_groups_whole() -> None:
    groups = np.array([7, 7, 3, 3, 3, 9])
    for idx in fi._resamples(groups, len(groups), 20, 0):
        picked = groups[idx]
        for g, size in [(7, 2), (3, 3), (9, 1)]:
            assert np.sum(picked == g) % size == 0


def test_paired_diff() -> None:
    y, pred, score = _toy()
    same = fi.paired_diff_ci(y, pred, score, pred, score, n_boot=100)
    assert same["diff"] == 0 and same["lo"] == 0 and same["hi"] == 0
    worse = 1 - pred
    d = fi.paired_diff_ci(y, pred, score, worse, -score, n_boot=100)
    assert d["lo"] > 0 and d["share_above_0"] == 1.0


def test_evaluate_row() -> None:
    y, pred, score = _toy()
    row = fi.evaluate("m", "R test", y, pred, score, NAMES, n_boot=50)
    assert row["n"] == 400 and row["macro_f1_lo"] <= row["macro_f1"] <= row["macro_f1_hi"]
    assert 0 < row["recall_real"] <= 1 and 0 < row["recall_fake"] <= 1


def test_unknown_metric() -> None:
    with pytest.raises(ValueError):
        fi._metric("auc_pr", np.array([0]), np.array([0]), np.array([0.0]))
