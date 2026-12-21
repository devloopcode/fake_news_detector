"""Row filtering and train/validation/test splits (step 4).

Three parts:

1. **Row filtering** (``drop_reasons``): applies the row rules approved in step 2
   (R1 blank text, R2 near-duplicate copies, R3 mixed-label groups, R4 non-English)
   plus two found in step 3 (empty after cleaning, exact duplicate after cleaning).
2. **Random split** (``grouped_stratified_split``): stratified by label, and grouped,
   so texts that are near-duplicates of each other always land in the same split (R6).
3. **Source split** (``source_groups``, ``source_split``): a harder test set made of
   whole sources the model never saw in training.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Order matters: a row gets the FIRST reason that applies, so each dropped row is
# counted once.
DROP_REASONS: tuple[str, ...] = (
    "blank_text",            # R1
    "non_english",           # R4
    "mixed_label_group",     # R3: the same text with both labels
    "near_dup_copy",         # R2: a copy of an earlier text (first one kept)
    "empty_after_cleaning",  # step 3: only boilerplate
    "exact_dup_after_cleaning",  # step 3: identical once boilerplate was removed
)

KEEP_LANGS: frozenset[str] = frozenset({"en", "unknown"})


def drop_reasons(
    df: pd.DataFrame,
    label_col: str = "label",
    text_col: str = "content_clean",
    group_col: str = "near_dup_group",
) -> pd.Series:
    """Return, for each row, why it is dropped ("" = kept).

    Expects the columns saved by step 3: ``blank_text``, ``lang``, the near-duplicate
    group (-1 = no group, e.g. blank) and the cleaned text. Within a near-duplicate
    group, and among identical cleaned texts, the first row (in file order) is kept.
    """
    reason = pd.Series("", index=df.index, dtype=object)

    def mark(mask: pd.Series, name: str) -> None:
        reason[mask & reason.eq("")] = name

    groups = df[group_col]
    in_group = groups >= 0
    n_labels = df.loc[in_group, label_col].groupby(groups[in_group]).transform("nunique")
    mixed = pd.Series(False, index=df.index)
    mixed[n_labels.index] = n_labels > 1

    mark(df["blank_text"].astype(bool), "blank_text")
    mark(~df["lang"].isin(KEEP_LANGS), "non_english")
    mark(mixed, "mixed_label_group")
    mark(in_group & groups.duplicated(keep="first"), "near_dup_copy")
    text = df[text_col].fillna("")
    mark(text.str.strip().eq(""), "empty_after_cleaning")
    still = reason.eq("")
    dup = pd.Series(False, index=df.index)
    dup[still] = text[still].duplicated(keep="first")
    mark(dup, "exact_dup_after_cleaning")
    return reason


def drop_table(reasons: pd.Series, labels: pd.Series, names: dict[int, str]) -> pd.DataFrame:
    """Count rows per drop reason and label (plus totals), in ``DROP_REASONS`` order."""
    r = reasons.replace("", "kept")
    t = pd.crosstab(r, labels).reindex([*DROP_REASONS, "kept"]).fillna(0).astype(int)
    t.columns = [names.get(c, str(c)) for c in t.columns]
    t["total"] = t.sum(axis=1)
    return t


def singleton_groups(groups: pd.Series) -> pd.Series:
    """Give every row with group -1 (no shingles) its own unique group id."""
    out = groups.copy()
    blank = out < 0
    start = int(out.max()) + 1 if (~blank).any() else 0
    out[blank] = np.arange(start, start + int(blank.sum()))
    return out


def grouped_stratified_split(
    groups: pd.Series,
    labels: pd.Series,
    test_size: float,
    val_size: float,
    seed: int,
) -> pd.Series:
    """Split rows into "train" / "val" / "test", keeping each group in one split.

    The split is done on **groups**: each group gets the majority label of its rows
    and groups are split with stratification on that label. Almost all groups have
    a single row, so row proportions end up very close to the requested ones.

    Args:
        groups: Group id per row (rows that must stay together share an id).
        labels: Label per row (same index).
        test_size, val_size: Shares of the whole data, e.g. 0.15 and 0.15.
        seed: Random seed.
    """
    g_label = labels.groupby(groups).agg(lambda s: s.value_counts().idxmax())
    g_ids = g_label.index.to_numpy()
    rest, test = train_test_split(
        g_ids, test_size=test_size, stratify=g_label.to_numpy(), random_state=seed
    )
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        rest, test_size=rel_val, stratify=g_label.loc[rest].to_numpy(), random_state=seed
    )
    where = pd.Series("train", index=g_ids, dtype=object)
    where[val] = "val"
    where[test] = "test"
    return groups.map(where).rename("split")


# ------------------------------------------------------------ source split

# Pseudo-sources, from the step-2 fingerprints of the RAW text. Checked in this order;
# the first that matches wins. These flags are used only to decide the split, never as
# model features (the fingerprints themselves were removed in step 3).
SOURCE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("reuters", ("reuters_tag", "reuters_dateline_start")),
    ("nyt", ("title_suffix_nyt",)),
    ("breitbart", ("title_suffix_breitbart",)),
    ("21wire", ("mentions_21wire",)),
    ("featured_image", ("featured_image", "getty_images")),
    ("title_tag", ("title_media_tag",)),
)


def source_groups(flags: pd.DataFrame) -> pd.Series:
    """Approximate source of each article from raw-text fingerprints ("other" if none)."""
    out = pd.Series("other", index=flags.index, dtype=object)
    for name, cols in SOURCE_RULES:
        hit = flags[list(cols)].any(axis=1) & out.eq("other")
        out[hit] = name
    return out.rename("source_group")


def source_split(
    sources: pd.Series,
    groups: pd.Series,
    labels: pd.Series,
    test_sources: Sequence[str],
    val_size: float,
    seed: int,
) -> pd.Series:
    """Hold out whole sources as the test set; split the rest into train/val.

    - ``test``: every row whose source is in ``test_sources``.
    - ``excluded``: rows from other sources that share a near-duplicate group with a
      test row (the same story re-posted elsewhere). Keeping them in training would
      leak the test articles, so they are left out of this split.
    - ``train`` / ``val``: the remaining rows, grouped and stratified, with ``val_size``
      as a share of those rows.
    """
    unknown = set(test_sources) - set(sources.unique())
    if unknown:
        raise ValueError(f"unknown source group(s): {sorted(unknown)}")
    is_test = sources.isin(test_sources)
    test_groups = set(groups[is_test])
    excluded = ~is_test & groups.isin(test_groups)
    out = pd.Series("", index=sources.index, dtype=object)
    out[is_test] = "test"
    out[excluded] = "excluded"
    rest = out.eq("")
    g_rest, y_rest = groups[rest], labels[rest]
    g_label = y_rest.groupby(g_rest).agg(lambda s: s.value_counts().idxmax())
    train, val = train_test_split(
        g_label.index.to_numpy(), test_size=val_size,
        stratify=g_label.to_numpy(), random_state=seed,
    )
    where = pd.Series("train", index=g_label.index, dtype=object)
    where[val] = "val"
    out[rest] = g_rest.map(where)
    return out.rename("split_source")


# ------------------------------------------------------------ checks


def split_summary(split: pd.Series, labels: pd.Series, names: dict[int, str]) -> pd.DataFrame:
    """Rows per split, share of the total, and share of each class within the split."""
    t = pd.crosstab(split, labels)
    t.columns = [names.get(c, str(c)) for c in t.columns]
    out = t.copy()
    out["rows"] = t.sum(axis=1)
    out["% of rows"] = (out["rows"] / out["rows"].sum() * 100).round(2)
    for c in t.columns:
        out[f"% {c}"] = (t[c] / out["rows"] * 100).round(2)
    order = [s for s in ["train", "val", "test", "excluded"] if s in out.index]
    return out.loc[order]


def groups_crossing_splits(groups: pd.Series, split: pd.Series) -> int:
    """Number of groups whose rows are in more than one split (must be 0)."""
    used = split.isin(["train", "val", "test"])
    return int((split[used].groupby(groups[used]).nunique() > 1).sum())


def plot_split_balance(
    summaries: dict[str, pd.DataFrame], class_names: Sequence[str], path: Path
) -> Path:
    """Stacked bars: rows per class in each split, one panel per split scheme."""
    import matplotlib.pyplot as plt

    colors = ["#4C72B0", "#DD8452"]
    fig, axes = plt.subplots(1, len(summaries), figsize=(5 * len(summaries), 4), squeeze=False)
    for ax, (title, t) in zip(axes[0], summaries.items()):
        bottom = np.zeros(len(t))
        for name, color in zip(class_names, colors):
            vals = t[name].to_numpy()
            ax.bar(t.index, vals, bottom=bottom, label=name, color=color)
            for i, (b, v) in enumerate(zip(bottom, vals)):
                if v:
                    ax.annotate(f"{v:,}", (i, b + v / 2), ha="center", va="center",
                                fontsize=8, color="white")
            bottom += vals
        ax.set_title(title)
        ax.set_ylabel("articles")
    axes[0][0].legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
