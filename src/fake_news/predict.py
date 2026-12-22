"""Train, save and use the chosen model on new articles (step 9).

The model is the step-6 choice (``model:`` in ``configs/config.yaml``: lemmatized text,
word 1-2 TF-IDF, linear SVM). New articles go through **exactly** the same text steps as
the training data: de-leaking (``clean_title`` / ``remove_leakage``), then normalization
with the chosen options, then title + " " + text.

Command line (from the project root, with the virtual environment active)::

    python -m fake_news.predict train
    python -m fake_news.predict predict --title "..." --text "..." --explain
    python -m fake_news.predict predict --input articles.csv --output predictions.csv

Python::

    from fake_news.predict import load_model, predict
    bundle = load_model()
    predict(bundle, titles=["..."], texts=["..."])

Reminder: the model learned the style, sources and topics of the WELFake outlets. Its
output says "this reads like the articles labelled fake/real in WELFake", **not** whether
an article is true.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from fake_news.config import Config, load_config
from fake_news.preprocess import PreprocessOptions, clean_title, normalize, remove_leakage

MODEL_FILE = "step09_svm_random.joblib"
CARD_FILE = "step09_model_card.json"
# Training articles are rarely this short (step 1); below it the score means little.
MIN_WORDS = 50
# For a linear SVM, |score| < 1 means "inside the margin": the training data didn't
# separate such cases cleanly. It is not a probability.
MARGIN = 1.0

DISCLAIMER = ("Style/source classifier trained on WELFake: it does not check facts. "
              "'fake' means 'reads like the articles labelled fake in this dataset'.")


# ============================================================ text preparation


def prepare_text(title: object, text: object, options: PreprocessOptions) -> str:
    """Raw title and body -> the model's input string (same steps as training)."""
    t = normalize(clean_title(title), options)
    b = normalize(remove_leakage(text), options)
    return (t + " " + b).strip()


def _language(text: str) -> str:
    from fake_news.eda import detect_languages

    return str(detect_languages(pd.Series([text])).iloc[0])


def input_warnings(title: object, text: object, prepared: str) -> list[str]:
    """Reasons the score may not be meaningful for this input."""
    out = []
    n_words = len(prepared.split())
    if n_words == 0:
        return ["empty after cleaning"]
    if n_words < MIN_WORDS:
        out.append(f"short input ({n_words} words; training articles are much longer)")
    raw = f"{title if isinstance(title, str) else ''} {text if isinstance(text, str) else ''}"
    lang = _language(raw)
    if lang not in ("en", "unknown"):
        out.append(f"not English (detected '{lang}'); the model saw English only")
    return out


# ============================================================ training and saving


def default_model_path(cfg: Config) -> Path:
    return cfg.paths["models_dir"] / MODEL_FILE


def margin_report(y_true: np.ndarray, score: np.ndarray, margin: float = MARGIN) -> dict[str, float]:
    """How often scores fall inside the SVM margin, and the error rate inside vs outside."""
    y_true, score = np.asarray(y_true), np.asarray(score)
    inside = np.abs(score) < margin
    err = (score > 0).astype(int) != y_true
    rate = lambda m: float(err[m].mean()) if m.any() else 0.0  # noqa: E731
    return {"share_inside": float(inside.mean()), "error_inside": rate(inside),
            "error_outside": rate(~inside),
            "share_of_errors_inside": float(err[inside].sum() / max(err.sum(), 1))}


def train(cfg: Config | None = None, verbose: bool = True) -> dict[str, Any]:
    """Fit the chosen pipeline on the **random split's train rows** and score it on validation.

    The test sets are not touched. Returns a bundle: ``{"pipeline", "options", "meta"}``.
    """
    from fake_news import evaluate as ev
    from fake_news import experiments as ex
    from fake_news.data import load_modelling_data

    cfg = cfg or load_config()
    label = cfg.data["label_column"]
    names = {int(k): v for k, v in cfg.data["label_names"].items()}
    options = ex.chosen_options(cfg)

    t0 = time.time()
    data = load_modelling_data(cfg)
    deleaked = pd.read_parquet(cfg.paths["interim_dir"] / "deleaked.parquet",
                               columns=["row_id", "title_deleaked", "text_deleaked"])
    text = ex.model_texts(data, deleaked, options)
    del deleaked
    tr = data.index[data["split_random"].eq("train")]
    va = data.index[data["split_random"].eq("val")]
    if verbose:
        print(f"text built in {time.time() - t0:.0f} s: {len(tr)} train, {len(va)} val rows")

    t0 = time.time()
    pipe = ex.build_chosen_pipeline(cfg).fit(text[tr], data.loc[tr, label])
    fit_s = time.time() - t0
    score = pipe.decision_function(text[va])
    m = ev.classification_metrics(data.loc[va, label], (score > 0).astype(int), score, names)
    if verbose:
        print(f"fitted in {fit_s:.0f} s; validation macro-F1 {m['macro_f1']:.4f}, "
              f"ROC-AUC {m['roc_auc']:.4f}")

    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": dict(cfg.raw["model"]),
        "text_options": options.__dict__,
        "label_names": names,
        "trained_on": "split_random == 'train'",
        "n_train": int(len(tr)),
        "n_features": int(len(pipe[:-1].get_feature_names_out())),
        "validation": {"split": "split_random == 'val'", "n": int(len(va)),
                       "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                       "roc_auc": m["roc_auc"],
                       "recall": {c: m["per_class"][c]["recall"] for c in names.values()},
                       "margin": margin_report(data.loc[va, label].to_numpy(), score)},
        "fit_seconds": round(fit_s, 1),
        "sklearn_version": sklearn.__version__,
        "seed": cfg.seed,
        "disclaimer": DISCLAIMER,
    }
    return {"pipeline": pipe, "options": options, "meta": meta}


def save_model(bundle: dict[str, Any], path: str | Path, card: str | Path | None = None) -> Path:
    """Save the bundle with joblib, and optionally its metadata as a JSON model card."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    if card is not None:
        Path(card).write_text(json.dumps(bundle["meta"], indent=2) + "\n", encoding="utf-8")
    return path


def load_model(path: str | Path | None = None) -> dict[str, Any]:
    """Load a saved bundle (default: ``models/step09_svm_random.joblib``).

    Only load files you created yourself: joblib files can run code when loaded.
    """
    path = Path(path) if path is not None else default_model_path(load_config())
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Train it first: python -m fake_news.predict train")
    bundle = joblib.load(path)
    saved = bundle["meta"].get("sklearn_version")
    if saved != sklearn.__version__:
        warnings.warn(f"model saved with scikit-learn {saved}, running {sklearn.__version__}; "
                      "re-train if results look wrong", stacklevel=2)
    return bundle


# ============================================================ prediction


def predict(bundle: dict[str, Any], titles: Sequence[object], texts: Sequence[object],
            check_inputs: bool = True) -> pd.DataFrame:
    """Score raw articles.

    Returns one row per article:
        ``label`` (0/1), ``label_name``, ``score`` (SVM decision value: > 0 leans
        towards label 1), ``confidence`` (``"inside margin"`` if ``|score| < 1``, else
        ``"outside margin"``), ``warnings`` (``"; "``-joined, empty if none).
    """
    if len(titles) != len(texts):
        raise ValueError("titles and texts must have the same length")
    names = bundle["meta"]["label_names"]
    prepared = [prepare_text(t, x, bundle["options"]) for t, x in zip(titles, texts)]
    score = bundle["pipeline"].decision_function(prepared)
    label = (score > 0).astype(int)
    notes = [input_warnings(t, x, p) if check_inputs else [] for t, x, p in zip(titles, texts, prepared)]
    return pd.DataFrame({
        "label": label,
        "label_name": [names[int(k)] for k in label],
        "score": np.round(score, 4),
        "confidence": np.where(np.abs(score) < MARGIN, "inside margin", "outside margin"),
        "warnings": ["; ".join(n) for n in notes],
    })


def explain_one(bundle: dict[str, Any], title: object, text: object, n: int = 8) -> pd.DataFrame:
    """Features that pushed this article's score the most, each way (see ``analysis.explain``)."""
    from fake_news.analysis import explain

    names = bundle["meta"]["label_names"]
    out = explain(bundle["pipeline"], prepare_text(title, text, bundle["options"]), n=n)
    out["toward"] = np.where(out["contribution"] > 0, names[1], names[0])
    return out


# ============================================================ command line


def _read_csv(path: Path, title_col: str, text_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in (title_col, text_col) if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing column(s) {missing}; found {list(df.columns)}")
    return df


def _cmd_train(args: argparse.Namespace) -> None:
    cfg = load_config()
    bundle = train(cfg)
    path = Path(args.output) if args.output else default_model_path(cfg)
    card = cfg.paths["metrics_dir"] / CARD_FILE
    save_model(bundle, path, card)
    print(f"saved {path}\nsaved {card}")


def _cmd_predict(args: argparse.Namespace) -> None:
    bundle = load_model(args.model)
    if args.input:
        df = _read_csv(Path(args.input), args.title_col, args.text_col)
        out = pd.concat([df.reset_index(drop=True),
                         predict(bundle, df[args.title_col].tolist(), df[args.text_col].tolist())], axis=1)
        if args.output:
            out.to_csv(args.output, index=False)
            print(f"wrote {len(out)} predictions to {args.output}")
        else:
            out.drop(columns=[args.text_col]).to_csv(sys.stdout, index=False)
        print(DISCLAIMER, file=sys.stderr)
        return

    text = Path(args.text_file).read_text(encoding="utf-8") if args.text_file else args.text
    if text is None and args.title is None:
        raise SystemExit("give --text/--text-file (and optionally --title), or --input file.csv")
    row = predict(bundle, [args.title or ""], [text or ""]).iloc[0]
    if args.json:
        print(json.dumps({**row.to_dict(), "label": int(row["label"]), "score": float(row["score"]),
                          "disclaimer": DISCLAIMER}, indent=2))
    else:
        print(f"prediction: {row['label_name']}  (score {row['score']:+.3f}, {row['confidence']})")
        if row["warnings"]:
            print(f"warnings:   {row['warnings']}")
        print(DISCLAIMER)
    if args.explain:
        print("\nwords that pushed the score most (contribution = weight x TF-IDF value):")
        print(explain_one(bundle, args.title or "", text or "").to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m fake_news.predict", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="fit the chosen model on the random-split train rows and save it")
    t.add_argument("--output", help=f"model path (default: models/{MODEL_FILE})")
    t.set_defaults(func=_cmd_train)

    q = sub.add_parser("predict", help="score one article or a CSV of articles")
    q.add_argument("--model", help=f"model path (default: models/{MODEL_FILE})")
    q.add_argument("--title", help="article title")
    g = q.add_mutually_exclusive_group()
    g.add_argument("--text", help="article body")
    g.add_argument("--text-file", help="file holding the article body")
    g.add_argument("--input", help="CSV with one article per row")
    q.add_argument("--title-col", default="title", help="title column in --input (default: title)")
    q.add_argument("--text-col", default="text", help="text column in --input (default: text)")
    q.add_argument("--output", help="CSV to write when using --input (default: print)")
    q.add_argument("--explain", action="store_true", help="show the features behind one prediction")
    q.add_argument("--json", action="store_true", help="print one prediction as JSON")
    q.set_defaults(func=_cmd_predict)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
