"""TF-IDF + logistic regression baseline (step 5).

The text is already tokenized by ``fake_news.preprocess`` (space-separated tokens,
lowercased, ``!``/``?`` kept as tokens), so the vectorizer only splits on spaces.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Any run of non-space characters is a token: keeps "!" and "?" (the default
# pattern \b\w\w+\b would drop them, and every one-letter word like "s" or "t").
TOKEN_PATTERN = r"\S+"


def build_tfidf_logreg(
    tfidf: dict[str, Any] | None = None, logreg: dict[str, Any] | None = None, seed: int = 42
) -> Pipeline:
    """A two-step pipeline: ``TfidfVectorizer`` then ``LogisticRegression``.

    Args:
        tfidf: Extra/overriding ``TfidfVectorizer`` arguments (``ngram_range`` may be a list).
        logreg: Extra/overriding ``LogisticRegression`` arguments.
        seed: ``random_state`` for the classifier.
    """
    t = {"token_pattern": TOKEN_PATTERN, "lowercase": False, "dtype": np.float32}
    t.update(tfidf or {})
    if "ngram_range" in t:
        t["ngram_range"] = tuple(t["ngram_range"])
    lr = {"alpha": 1.0, "solver": "lbfgs", "max_iter": 2000}
    lr.update(logreg or {})
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**t)),
            ("clf", LogisticRegression(random_state=seed, **lr)),
        ]
    )


def build_dummy(strategy: str, seed: int = 42) -> DummyClassifier:
    """A model that ignores the text: ``most_frequent`` or ``stratified`` (random guesses)."""
    return DummyClassifier(strategy=strategy, random_state=seed)


def top_coefficients(pipe: Pipeline, n: int = 20) -> pd.DataFrame:
    """The ``n`` features with the largest positive and negative weights.

    A positive weight pushes towards class 1 (``clf.classes_[1]``), a negative one
    towards class 0.
    """
    names = pipe.named_steps["tfidf"].get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_[0]
    order = np.argsort(coef)
    neg, pos = order[:n], order[::-1][:n]
    return pd.DataFrame(
        {
            "toward_0": names[neg],
            "weight_0": coef[neg].round(3),
            "toward_1": names[pos],
            "weight_1": coef[pos].round(3),
        }
    )
