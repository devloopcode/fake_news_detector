"""Tests for fake_news.predict (toy model: no real data or saved model needed)."""

import json

import numpy as np
import pandas as pd
import pytest
import sklearn

from fake_news import experiments as ex
from fake_news import predict as P
from fake_news.preprocess import PreprocessOptions, clean_title, remove_leakage

OPTS = PreprocessOptions(lemmatize=True)
REAL = ["the senate voted on the bill on tuesday", "officials said the talks continue",
        "the minister said on tuesday", "the court ruled on the case"] * 5
FAKE = ["you won t believe this !", "shocking truth they hide !",
        "wow ! liberals are furious ?", "this is insane ! share now"] * 5
LONG_REAL = " ".join(["Officials said the senate voted on the bill on Tuesday."] * 8)


@pytest.fixture(scope="module")
def bundle() -> dict:
    pipe = ex.build_pipeline("word 1-2", "linear_svm", alpha=0.1)
    pipe.named_steps["features"].min_df = 1  # the toy corpus is tiny
    pipe.fit([P.prepare_text("", t, OPTS) for t in REAL + FAKE], [0] * 20 + [1] * 20)
    meta = {"label_names": {0: "real", 1: "fake"}, "sklearn_version": sklearn.__version__}
    return {"pipeline": pipe, "options": OPTS, "meta": meta}


def test_prepare_text_matches_training_path() -> None:
    title = "Geese Were Running | Breitbart"
    text = "WASHINGTON (Reuters) - Geese were running! Photo by John Smith/Getty Images. See https://x.com"
    deleaked = pd.DataFrame({"row_id": [7], "title_deleaked": [clean_title(title)],
                             "text_deleaked": [remove_leakage(text)]})
    expected = ex.model_texts(pd.DataFrame({"row_id": [7]}), deleaked, OPTS).iloc[0]
    got = P.prepare_text(title, text, OPTS)
    assert got == expected
    assert "reuters" not in got and "getty" not in got and "http" not in got


def test_prepare_text_handles_missing() -> None:
    assert P.prepare_text(None, float("nan"), OPTS) == ""


def test_predict_columns_and_labels(bundle: dict) -> None:
    out = P.predict(bundle, ["", "", ""], [LONG_REAL, "Shocking truth they hide! Share now!", ""])
    assert list(out.columns) == ["label", "label_name", "score", "confidence", "warnings"]
    assert out["label"].tolist()[:2] == [0, 1]
    assert out["label_name"].tolist()[:2] == ["real", "fake"]
    assert set(out["confidence"]) <= {"inside margin", "outside margin"}
    assert out.loc[0, "warnings"] == ""
    assert out.loc[1, "warnings"].startswith("short input")
    assert out.loc[2, "warnings"] == "empty after cleaning"
    assert np.sign(out.loc[0, "score"]) == -1


def test_margin_report() -> None:
    r = P.margin_report(np.array([0, 1, 1, 0]), np.array([-2.0, 0.5, -0.5, 3.0]))
    assert r["share_inside"] == 0.5
    assert r["error_inside"] == 0.5 and r["error_outside"] == 0.5
    assert r["share_of_errors_inside"] == 0.5


def test_predict_length_mismatch(bundle: dict) -> None:
    with pytest.raises(ValueError):
        P.predict(bundle, ["a"], ["b", "c"])


def test_non_english_warning() -> None:
    fr = ("Le gouvernement a annoncé mardi une nouvelle réforme des retraites, "
          "qui sera présentée au parlement la semaine prochaine selon les ministres.")
    assert any("not English" in w for w in P.input_warnings("", fr, fr.lower()))


def test_explain_one(bundle: dict) -> None:
    out = P.explain_one(bundle, "", "shocking truth they hide !")
    assert {"feature", "contribution", "toward"} <= set(out.columns)
    assert (out.loc[out["contribution"] > 0, "toward"] == "fake").all()


def test_save_load_round_trip(bundle: dict, tmp_path) -> None:
    path = P.save_model(bundle, tmp_path / "m.joblib", card=tmp_path / "card.json")
    loaded = P.load_model(path)
    a = P.predict(bundle, [""], [LONG_REAL], check_inputs=False)
    b = P.predict(loaded, [""], [LONG_REAL], check_inputs=False)
    pd.testing.assert_frame_equal(a, b)
    assert json.loads((tmp_path / "card.json").read_text())["label_names"] == {"0": "real", "1": "fake"}


def test_load_warns_on_version_change(bundle: dict, tmp_path) -> None:
    old = {**bundle, "meta": {**bundle["meta"], "sklearn_version": "0.0.1"}}
    path = P.save_model(old, tmp_path / "old.joblib")
    with pytest.warns(UserWarning, match="scikit-learn 0.0.1"):
        P.load_model(path)


def test_load_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Train it first"):
        P.load_model(tmp_path / "nope.joblib")


def test_cli_csv_and_json(bundle: dict, tmp_path, capsys) -> None:
    model = P.save_model(bundle, tmp_path / "m.joblib")
    src = tmp_path / "in.csv"
    pd.DataFrame({"headline": ["a", "b"], "body": [LONG_REAL, "Shocking truth they hide!"]}).to_csv(src, index=False)
    dst = tmp_path / "out.csv"
    P.main(["predict", "--model", str(model), "--input", str(src), "--output", str(dst),
            "--title-col", "headline", "--text-col", "body"])
    out = pd.read_csv(dst)
    assert out["label_name"].tolist() == ["real", "fake"] and "headline" in out.columns

    capsys.readouterr()
    P.main(["predict", "--model", str(model), "--text", LONG_REAL, "--json"])
    row = json.loads(capsys.readouterr().out)
    assert row["label_name"] == "real" and isinstance(row["score"], float)


def test_cli_missing_columns(bundle: dict, tmp_path) -> None:
    model = P.save_model(bundle, tmp_path / "m.joblib")
    src = tmp_path / "in.csv"
    pd.DataFrame({"x": [1]}).to_csv(src, index=False)
    with pytest.raises(SystemExit, match="missing column"):
        P.main(["predict", "--model", str(model), "--input", str(src)])
