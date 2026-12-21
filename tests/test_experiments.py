"""Tests for fake_news.experiments."""

import numpy as np
import pandas as pd
import pytest

from fake_news import experiments as ex

NAMES = {0: "real", 1: "fake"}
REAL = ["the senate voted on the bill", "officials said the talks continue",
        "the minister said on tuesday", "the court ruled on the case"] * 5
FAKE = ["you won t believe this !", "shocking truth they hide !",
        "wow ! liberals are furious ?", "this is insane ! share now"] * 5


@pytest.mark.parametrize("features", list(ex.FEATURES))
@pytest.mark.parametrize("clf", ex.CLASSIFIERS)
def test_every_combination_learns_toy_task(features: str, clf: str) -> None:
    X, y = REAL + FAKE, [0] * 20 + [1] * 20
    pipe = ex.build_pipeline(features, clf, alpha=0.1)
    feats = pipe.named_steps["features"]
    vectorizers = [t for _, t in feats.transformer_list] if hasattr(feats, "transformer_list") else [feats]
    for v in vectorizers:
        v.min_df = 1  # the toy corpus is tiny
    pipe.fit(X, y)
    assert (pipe.predict(X) == np.array(y)).mean() == 1.0
    s = ex.scores_for_class1(pipe.named_steps["clf"], pipe.named_steps["features"].transform(FAKE[:1]))
    assert s.shape == (1,)


def test_unknown_names() -> None:
    with pytest.raises(ValueError):
        ex.build_classifier("forest")
    with pytest.raises(ValueError):
        ex.build_pipeline("bpe", "logreg", 1.0)


def test_svm_alpha_is_inverse_c() -> None:
    assert ex.build_classifier("linear_svm", alpha=0.25).C == pytest.approx(4.0)


def test_cross_source_sets() -> None:
    data = pd.DataFrame({
        "label":        [0, 1, 0, 1, 1, 0, 0, 1],
        "source_group": ["reuters", "other", "other", "title_tag", "21wire", "nyt", "other", "title_tag"],
        "split_source": ["train", "train", "val", "train", "val", "test", "train", "train"],
        "split_group":  [1, 2, 3, 4, 5, 6, 7, 2],   # row 7 shares a group with train row 1
    })
    tr, va = ex.cross_source_sets(data)
    assert list(tr) == [0, 1]
    assert list(va) == [2, 3, 4, 6]   # nyt (test split) never used; row 7 removed (group 2)


def test_fit_score_row() -> None:
    from fake_news.experiments import word_tfidf
    v = word_tfidf(2, min_df=1)
    X = v.fit_transform(REAL + FAKE)
    row = ex.fit_score(ex.build_classifier("logreg", 0.1), X, [0] * 20 + [1] * 20,
                       X, [0] * 20 + [1] * 20, NAMES)
    assert row["macro_f1"] == 1.0 and set(row) >= {"recall_real", "recall_fake", "fit_s"}


def test_model_texts_matches_step3_layout() -> None:
    from fake_news.preprocess import PreprocessOptions

    data = pd.DataFrame({"row_id": [5, 3]}, index=[10, 11])
    deleaked = pd.DataFrame({"row_id": [3, 5], "title_deleaked": ["Geese Were", None],
                             "text_deleaked": ["Running fast!", "Hello World"]})
    out = ex.model_texts(data, deleaked, PreprocessOptions(lemmatize=True))
    assert list(out.index) == [10, 11]
    assert out[10] == "hello world"
    assert out[11] == "goose were run fast !"  # short words like "were" are not lemmatized


def test_chosen_config_round_trip() -> None:
    from fake_news.config import load_config

    cfg = load_config()
    assert ex.chosen_options(cfg).lemmatize is True
    pipe = ex.build_chosen_pipeline(cfg)
    assert pipe.named_steps["clf"].C == pytest.approx(1 / float(cfg.raw["model"]["alpha"]))
