"""Final evaluation on the test sets (step 10).

- ``bootstrap_ci``: 95% confidence intervals for macro-F1, accuracy and ROC-AUC by
  resampling **near-duplicate groups** (rewritten copies of a story move together).
- ``paired_diff_ci``: the same resampling for the *difference* between two models scored
  on the same articles, so the comparison accounts for which articles are hard.
- ``evaluate``: one result row (point estimates + intervals + per-class recall).

The test sets are used once: the models and settings are frozen before this step.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

METRICS = ("macro_f1", "accuracy", "roc_auc")


def _macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    f1s = []
    for c in (0, 1):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def _metric(name: str, y: np.ndarray, pred: np.ndarray, score: np.ndarray) -> float:
    if name == "macro_f1":
        return _macro_f1(y, pred)
    if name == "accuracy":
        return float(np.mean(y == pred))
    if name == "roc_auc":
        return float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else np.nan
    raise ValueError(f"unknown metric: {name}")


def _resamples(groups: np.ndarray | None, n: int, n_boot: int, seed: int):
    """Yield row-index arrays, one per bootstrap resample (by group if groups given)."""
    rng = np.random.default_rng(seed)
    if groups is None:
        for _ in range(n_boot):
            yield rng.integers(0, n, n)
        return
    codes = np.unique(np.asarray(groups), return_inverse=True)[1]
    order = np.argsort(codes, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(codes[order])) + 1]
    members = np.split(order, starts[1:])
    k = len(members)
    for _ in range(n_boot):
        pick = rng.integers(0, k, k)
        yield np.concatenate([members[i] for i in pick])


def bootstrap_ci(y: Any, pred: Any, score: Any, groups: Any = None, n_boot: int = 1000,
                 seed: int = 42, level: float = 0.95) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap interval for each metric in ``METRICS``."""
    y, pred, score = np.asarray(y), np.asarray(pred), np.asarray(score, dtype=float)
    vals = {m: [] for m in METRICS}
    for idx in _resamples(groups, len(y), n_boot, seed):
        for m in METRICS:
            vals[m].append(_metric(m, y[idx], pred[idx], score[idx]))
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return {m: (float(np.nanquantile(v, lo)), float(np.nanquantile(v, hi))) for m, v in vals.items()}


def paired_diff_ci(y: Any, pred_a: Any, score_a: Any, pred_b: Any, score_b: Any,
                   groups: Any = None, metric: str = "macro_f1", n_boot: int = 1000,
                   seed: int = 42, level: float = 0.95) -> dict[str, float]:
    """Difference ``A - B`` on one metric, with a paired bootstrap interval.

    ``share_above_0`` is the share of resamples where A beats B.
    """
    y = np.asarray(y)
    pa, pb = np.asarray(pred_a), np.asarray(pred_b)
    sa, sb = np.asarray(score_a, dtype=float), np.asarray(score_b, dtype=float)
    diffs = np.array([_metric(metric, y[i], pa[i], sa[i]) - _metric(metric, y[i], pb[i], sb[i])
                      for i in _resamples(groups, len(y), n_boot, seed)])
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return {"diff": _metric(metric, y, pa, sa) - _metric(metric, y, pb, sb),
            "lo": float(np.quantile(diffs, lo)), "hi": float(np.quantile(diffs, hi)),
            "share_above_0": float(np.mean(diffs > 0))}


def evaluate(model: str, setting: str, y: Any, pred: Any, score: Any, names: dict[int, str],
             groups: Any = None, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """One flat row: n, metrics with 95% intervals, per-class recall."""
    y, pred = np.asarray(y), np.asarray(pred)
    ci = bootstrap_ci(y, pred, score, groups, n_boot, seed)
    row: dict[str, Any] = {"model": model, "setting": setting, "n": int(len(y))}
    for m in METRICS:
        row[m] = _metric(m, y, pred, np.asarray(score, dtype=float))
        row[f"{m}_lo"], row[f"{m}_hi"] = ci[m]
    for c, name in names.items():
        row[f"recall_{name}"] = float(np.mean(pred[y == c] == c)) if np.any(y == c) else np.nan
    return row
