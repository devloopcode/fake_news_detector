"""Error analysis and feature inspection for linear text models (step 7).

Works with any Pipeline whose last step is a linear classifier (``coef_``) and whose
earlier steps output one column per named feature (``get_feature_names_out``).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

# Feature groups for the ablation study. A feature (an n-gram such as "say on") belongs
# to a group if one of its tokens is in ``tokens`` or if it contains one of ``phrases``.
# Tokens are lemmatized lowercase forms (the chosen model's text), e.g. "said" -> "say".
FEATURE_GROUPS: dict[str, dict[str, tuple[str, ...]]] = {
    "source traces": {
        "tokens": ("via", "http", "https", "source", "snip", "reuters", "breitbart", "wfb",
                   "nyp", "rt", "print", "entire"),
        "phrases": ("read more", "more here", "more from", "0 0"),
    },
    "wire style": {
        "tokens": ("say", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
                   "sunday", "mr", "ms", "percent", "add"),
        "phrases": ("u s",),
    },
    "web style": {
        "tokens": ("!", "?", "watch", "just", "this", "t", "below", "anti"),
        "phrases": ("here s",),
    },
    "topic and time": {
        "tokens": ("2015", "2016", "2017", "2018", "october", "november", "hillary", "clinton",
                   "obama", "trump", "milo", "america"),
        "phrases": (),
    },
}


def feature_names(pipe: Pipeline) -> np.ndarray:
    """Names of the features the classifier sees (all steps except the last)."""
    return np.asarray(pipe[:-1].get_feature_names_out())


def top_features(pipe: Pipeline, n: int = 30) -> pd.DataFrame:
    """The ``n`` most negative (class 0) and most positive (class 1) weights."""
    names, coef = feature_names(pipe), pipe[-1].coef_[0]
    order = np.argsort(coef)
    neg, pos = order[:n], order[::-1][:n]
    return pd.DataFrame({"toward_0": names[neg], "weight_0": coef[neg].round(3),
                         "toward_1": names[pos], "weight_1": coef[pos].round(3)})


def ngram_mask(names: Iterable[str], tokens: Iterable[str] = (), phrases: Iterable[str] = ()) -> np.ndarray:
    """True for each n-gram that contains one of ``tokens`` or one of ``phrases``.

    Matching is on whole tokens: "say" matches "he say" but not "essay"; the phrase
    "read more" matches "read more" and "to read more" but not "read moreover".
    """
    tok = set(tokens)
    phr = [f" {p} " for p in phrases]
    out = []
    for name in names:
        parts = name.split(" ")
        padded = f" {name} "
        out.append(bool(tok.intersection(parts)) or any(p in padded for p in phr))
    return np.array(out, dtype=bool)


def group_mask(names: Iterable[str], group: str) -> np.ndarray:
    """``ngram_mask`` for a named group of ``FEATURE_GROUPS``."""
    g = FEATURE_GROUPS[group]
    return ngram_mask(names, g["tokens"], g["phrases"])


def explain(pipe: Pipeline, text: str, n: int = 8) -> pd.DataFrame:
    """Features that pushed one article's score the most, in each direction.

    For a linear model, score = bias + sum(weight * feature value), so each feature's
    contribution is simply ``weight * value``.
    """
    x = pipe[:-1].transform([text]).tocsr()
    names = feature_names(pipe)
    contrib = x.data * pipe[-1].coef_[0][x.indices]
    df = pd.DataFrame({"feature": names[x.indices], "contribution": contrib})
    df = df.sort_values("contribution")
    return pd.concat([df.head(n), df.tail(n)[::-1]]).drop_duplicates().round(4).reset_index(drop=True)


def error_rates(frame: pd.DataFrame, by: str | list[str], y_true: pd.Series,
                y_pred: Any) -> pd.DataFrame:
    """Rows, errors and error rate per group."""
    err = pd.Series(np.asarray(y_pred) != np.asarray(y_true), index=frame.index)
    t = err.groupby([frame[b] for b in ([by] if isinstance(by, str) else by)]).agg(["size", "sum", "mean"])
    t.columns = ["rows", "errors", "error rate"]
    t["error rate"] = t["error rate"].round(4)
    return t


def confident_errors(frame: pd.DataFrame, y_true: pd.Series, score: Any, n: int = 5) -> dict[str, pd.DataFrame]:
    """The ``n`` most confident false positives (real scored most "fake") and false negatives.

    ``score`` grows with the chance of class 1 (fake). Returns ``{"false_positives", "false_negatives"}``.
    """
    s = pd.Series(np.asarray(score), index=frame.index, name="score")
    y = np.asarray(y_true)
    fp = s[(y == 0) & (s > 0)].sort_values(ascending=False).head(n)
    fn = s[(y == 1) & (s <= 0)].sort_values().head(n)
    return {"false_positives": frame.loc[fp.index].assign(score=fp.round(3)),
            "false_negatives": frame.loc[fn.index].assign(score=fn.round(3))}
