"""Model selection on validation data (step 6).

- ``FEATURES``: named feature extractors (word / character TF-IDF, or both).
- ``build_classifier``: logistic regression, linear SVM or complement naive Bayes, with
  one strength parameter ``alpha`` each.
- ``cross_source_sets``: a validation set made of **sources not seen in training**,
  built only from the source split's train + val rows (its test set stays untouched).
- ``fit_score``: fit on one matrix, score on another, return one result row.
- ``build_pipeline``: the chosen configuration as a single scikit-learn Pipeline.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from fake_news.baseline import TOKEN_PATTERN
from fake_news.evaluate import classification_metrics

_WORD = {"token_pattern": TOKEN_PATTERN, "lowercase": False, "min_df": 3, "max_df": 0.95,
         "sublinear_tf": True, "dtype": np.float32}
_CHAR = {"analyzer": "char_wb", "min_df": 5, "max_df": 0.95, "sublinear_tf": True,
         "dtype": np.float32}


def word_tfidf(ngram_max: int = 2, **kw: Any) -> TfidfVectorizer:
    """TF-IDF on word n-grams of length 1..``ngram_max`` (tokens = space-separated)."""
    return TfidfVectorizer(**{**_WORD, "ngram_range": (1, ngram_max), **kw})


def char_tfidf(lo: int = 3, hi: int = 5, **kw: Any) -> TfidfVectorizer:
    """TF-IDF on character n-grams inside word boundaries (``char_wb``)."""
    return TfidfVectorizer(**{**_CHAR, "ngram_range": (lo, hi), **kw})


def word_char_tfidf() -> FeatureUnion:
    """Word 1-2-grams and character 3-5-grams side by side (each L2-normalized)."""
    return FeatureUnion([("word", word_tfidf(2)), ("char", char_tfidf(3, 5))])


FEATURES: dict[str, Callable[[], Any]] = {
    "word 1-2": lambda: word_tfidf(2),
    "word 1-3": lambda: word_tfidf(3),
    "char 3-5": lambda: char_tfidf(3, 5),
    "word 1-2 + char 3-5": word_char_tfidf,
}

CLASSIFIERS = ("logreg", "linear_svm", "complement_nb")


def build_classifier(name: str, alpha: float = 1.0, seed: int = 42) -> Any:
    """A classifier with one strength knob ``alpha`` (larger = more regularized/smoothed).

    - ``logreg``: ``LogisticRegression(alpha=alpha)`` (scikit-learn 1.10 API, alpha = 1/C).
    - ``linear_svm``: ``LinearSVC(C=1/alpha)`` (same convention as logreg).
    - ``complement_nb``: ``ComplementNB(alpha=alpha)`` (alpha = additive smoothing).
    """
    if name == "logreg":
        return LogisticRegression(alpha=alpha, solver="lbfgs", max_iter=3000, random_state=seed)
    if name == "linear_svm":
        return LinearSVC(C=1.0 / alpha, dual="auto", max_iter=5000, random_state=seed)
    if name == "complement_nb":
        return ComplementNB(alpha=alpha)
    raise ValueError(f"unknown classifier: {name}")


def scores_for_class1(clf: Any, X: Any) -> np.ndarray:
    """A score that grows with the chance of class 1 (probability or decision value)."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)


# Pseudo-sources used for the cross-source validation: (source_group, label) pairs.
CROSS_SOURCE_TRAIN: tuple[tuple[str, int], ...] = (("reuters", 0), ("other", 1))
CROSS_SOURCE_VAL: tuple[tuple[str, int], ...] = (("other", 0), ("title_tag", 1), ("21wire", 1))


def cross_source_sets(
    data: pd.DataFrame, label_col: str = "label",
    train_pairs: tuple[tuple[str, int], ...] = CROSS_SOURCE_TRAIN,
    val_pairs: tuple[tuple[str, int], ...] = CROSS_SOURCE_VAL,
) -> tuple[pd.Index, pd.Index]:
    """Index of training rows and of cross-source validation rows.

    Only rows in the source split's ``train`` or ``val`` are used, so the source test
    set is never touched. A validation row whose near-duplicate group also has a
    training row is removed (the same story would leak across).
    """
    pool = data[data["split_source"].isin(["train", "val"])]
    key = list(zip(pool["source_group"], pool[label_col]))
    in_train = pd.Series([k in train_pairs for k in key], index=pool.index)
    in_val = pd.Series([k in val_pairs for k in key], index=pool.index)
    train_groups = set(pool.loc[in_train, "split_group"])
    in_val &= ~pool["split_group"].isin(train_groups)
    return pool.index[in_train], pool.index[in_val]


def fit_score(
    clf: Any, X_tr: Any, y_tr: Any, X_ev: Any, y_ev: Any, names: dict[int, str]
) -> dict[str, Any]:
    """Fit ``clf`` and return macro-F1, accuracy, ROC-AUC, per-class recall and fit time."""
    t0 = time.time()
    clf.fit(X_tr, y_tr)
    fit_s = time.time() - t0
    m = classification_metrics(y_ev, clf.predict(X_ev), scores_for_class1(clf, X_ev), names)
    row = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "roc_auc": m["roc_auc"]}
    for c in names.values():
        row[f"recall_{c}"] = m["per_class"][c]["recall"]
    row["fit_s"] = round(fit_s, 1)
    return row


def build_pipeline(features: str, classifier: str, alpha: float, seed: int = 42) -> Pipeline:
    """The chosen configuration as one Pipeline (features -> classifier)."""
    if features not in FEATURES:
        raise ValueError(f"unknown features: {features}")
    return Pipeline([("features", FEATURES[features]()),
                     ("clf", build_classifier(classifier, alpha, seed))])


def model_texts(data: pd.DataFrame, deleaked: pd.DataFrame, options: Any) -> pd.Series:
    """Model input built from the de-leaked title/text with the given normalization options.

    Args:
        data: Rows to build (needs ``row_id``); the result is aligned with its index.
        deleaked: ``data/interim/deleaked.parquet`` (``row_id``, ``title_deleaked``, ``text_deleaked``).
        options: A ``fake_news.preprocess.PreprocessOptions``.

    Same layout as ``content_clean`` in step 3: normalized title + " " + normalized text.
    """
    from fake_news.preprocess import normalize

    d = deleaked.set_index("row_id").reindex(data["row_id"])
    title = d["title_deleaked"].fillna("").map(lambda s: normalize(s, options))
    text = d["text_deleaked"].fillna("").map(lambda s: normalize(s, options))
    out = (title + " " + text).str.strip()
    out.index = data.index
    return out.rename("model_text")


def chosen_options(cfg: Any) -> Any:
    """``PreprocessOptions`` for the chosen model: ``preprocess`` + ``model.text_options``."""
    from fake_news.preprocess import PreprocessOptions

    base = PreprocessOptions.from_dict(cfg.raw["preprocess"]).__dict__
    return PreprocessOptions(**{**base, **(cfg.raw["model"].get("text_options") or {})})


def build_chosen_pipeline(cfg: Any) -> Pipeline:
    """The step-6 choice from ``configs/config.yaml`` (``model:`` section) as a Pipeline."""
    m = cfg.raw["model"]
    return build_pipeline(m["features"], m["classifier"], float(m["alpha"]), cfg.seed)
