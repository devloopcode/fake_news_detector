"""Exploratory data analysis (EDA) helpers: summaries and charts.

Every function takes a DataFrame and returns a new object; nothing is modified in place.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; works without a screen (pytest, Colab, servers)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- basic tables


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count missing values per column, and empty/whitespace-only strings.

    A text that is ``""`` or ``"   "`` is not NaN to pandas, but it carries no
    information, so it is counted separately as ``n_blank``.

    Returns:
        DataFrame indexed by column with ``n_missing``, ``pct_missing``, ``n_blank``.
    """
    rows = []
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            blank = df[col].dropna().astype(str).str.strip().eq("")
            n_blank = int(blank.sum())
        else:
            n_blank = 0
        rows.append(
            {
                "column": col,
                "n_missing": n_missing,
                "pct_missing": 100 * n_missing / len(df),
                "n_blank": n_blank,
            }
        )
    return pd.DataFrame(rows).set_index("column")


def label_balance(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    """Count and percentage of rows per label."""
    counts = df[label_col].value_counts().sort_index()
    return pd.DataFrame({"count": counts, "pct": 100 * counts / counts.sum()})


def duplicate_report(
    df: pd.DataFrame, text_col: str = "text", title_col: str = "title", label_col: str = "label"
) -> dict[str, int]:
    """Count exact duplicates, and duplicates that appear with *both* labels.

    Missing and blank texts are excluded from the text-based counts, because many
    empty strings would otherwise look like "duplicates" of each other.

    Returns:
        Dict with:
        - ``dup_rows_title_text``: rows whose (title, text) pair already appeared above.
        - ``dup_rows_text``: rows whose non-blank text already appeared above.
        - ``unique_texts_duplicated``: distinct non-blank texts that occur more than once.
        - ``texts_with_both_labels``: distinct non-blank texts seen with label 0 AND label 1.
        - ``rows_with_conflicting_text``: rows whose text is one of those conflicting texts.
    """
    text = df[text_col]
    valid = text.notna() & text.astype(str).str.strip().ne("")
    sub = df.loc[valid]

    n_labels_per_text = sub.groupby(text_col)[label_col].nunique()
    conflicting = n_labels_per_text[n_labels_per_text > 1].index
    counts = sub[text_col].value_counts()

    return {
        "dup_rows_title_text": int(df.duplicated(subset=[title_col, text_col]).sum()),
        "dup_rows_text": int(sub[text_col].duplicated().sum()),
        "unique_texts_duplicated": int((counts > 1).sum()),
        "texts_with_both_labels": int(len(conflicting)),
        "rows_with_conflicting_text": int(sub[text_col].isin(conflicting).sum()),
    }


# ---------------------------------------------------------------- lengths


def add_length_columns(
    df: pd.DataFrame, text_col: str = "text", title_col: str = "title"
) -> pd.DataFrame:
    """Return a copy with character and word counts for title and text.

    Words are counted by splitting on whitespace: a rough but transparent count.
    Missing values count as length 0.
    """
    out = df.copy()
    for col in (title_col, text_col):
        s = out[col].fillna("").astype(str)
        out[f"{col}_chars"] = s.str.len()
        out[f"{col}_words"] = s.str.split().str.len()
    return out


def length_stats(
    df: pd.DataFrame, length_cols: list[str], label_col: str = "label"
) -> pd.DataFrame:
    """Describe length columns per label (count, mean, quartiles, max)."""
    return df.groupby(label_col)[length_cols].describe().T


# ---------------------------------------------------------------- language


def detect_languages(texts: pd.Series, max_chars: int = 1000, seed: int = 0) -> pd.Series:
    """Detect the language of each text with ``langdetect``.

    langdetect is a classic character n-gram language identifier. It is
    randomised internally, so we fix its seed for reproducible output.

    Args:
        texts: Series of strings (NaN allowed).
        max_chars: Only the first ``max_chars`` characters are used (faster, and
            enough to identify a language).
        seed: Seed for langdetect's internal randomness.

    Returns:
        Series of ISO language codes (``"en"``, ``"es"``...) aligned with ``texts``.
        Texts that are missing, blank or undetectable get ``"unknown"``.
    """
    from langdetect import DetectorFactory, LangDetectException, detect

    DetectorFactory.seed = seed

    def _one(x: object) -> str:
        if not isinstance(x, str) or not x.strip():
            return "unknown"
        try:
            return detect(x[:max_chars])
        except LangDetectException:
            return "unknown"

    return texts.map(_one)


# ---------------------------------------------------------------- examples


def sample_excerpts(
    df: pd.DataFrame,
    n: int,
    seed: int,
    label_col: str = "label",
    cols: tuple[str, ...] = ("title", "text"),
    max_chars: int = 150,
) -> pd.DataFrame:
    """Pick ``n`` random rows per label and shorten the text columns to excerpts."""
    parts = []
    for _, group in df.groupby(label_col):
        parts.append(group.sample(n=min(n, len(group)), random_state=seed))
    out = pd.concat(parts)
    for col in cols:
        out[col] = out[col].fillna("").astype(str).str.slice(0, max_chars).str.replace(
            r"\s+", " ", regex=True
        )
    return out[[c for c in ("row_id", label_col, *cols) if c in out.columns]]


# ---------------------------------------------------------------- charts


def plot_label_balance(balance: pd.DataFrame, path: Path, label_names: dict | None = None) -> Path:
    """Bar chart of articles per label, saved to ``path``."""
    names = [str(label_names.get(i, i)) if label_names else f"label {i}" for i in balance.index]
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(names, balance["count"], color=["#4C72B0", "#DD8452"][: len(names)])
    for bar, (cnt, pct) in zip(bars, balance[["count", "pct"]].itertuples(index=False)):
        ax.annotate(f"{cnt:,}\n({pct:.1f}%)", (bar.get_x() + bar.get_width() / 2, cnt),
                    ha="center", va="bottom", fontsize=9)
    ax.set_title("Number of articles per label")
    ax.set_xlabel("Label")
    ax.set_ylabel("Number of articles")
    ax.set_ylim(0, balance["count"].max() * 1.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_length_hist(
    df: pd.DataFrame,
    length_col: str,
    path: Path,
    title: str,
    xlabel: str,
    label_col: str = "label",
    log_x: bool = True,
    bins: int = 60,
) -> Path:
    """Overlaid histograms of a length column per label, saved to ``path``.

    With ``log_x`` the x-axis is logarithmic (lengths of 0 are left out of the
    plot, since log(0) is undefined): text lengths are heavily skewed, and a log
    scale shows short and long articles on the same chart.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    values = df[length_col]
    positive = values[values > 0]
    if log_x:
        edges = np.logspace(np.log10(positive.min()), np.log10(positive.max()), bins)
    else:
        edges = np.linspace(values.min(), values.max(), bins)
    for label, group in df.groupby(label_col):
        v = group[length_col]
        v = v[v > 0] if log_x else v
        ax.hist(v, bins=edges, alpha=0.5, label=f"label {label} (median {group[length_col].median():.0f})")
    if log_x:
        ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel + (" (log scale)" if log_x else ""))
    ax.set_ylabel("Number of articles")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_bar(
    values: pd.Series, path: Path, title: str, xlabel: str, ylabel: str, fmt: str = "{:,.0f}"
) -> Path:
    """Simple bar chart of a Series (index = bar names), with values written on top."""
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar([str(i) for i in values.index], values.to_numpy(), color="#4C72B0")
    for bar, v in zip(bars, values.to_numpy()):
        ax.annotate(fmt.format(v), (bar.get_x() + bar.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, values.max() * 1.15)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
