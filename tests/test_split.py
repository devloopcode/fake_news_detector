"""Tests for fake_news.split."""

import numpy as np
import pandas as pd
import pytest

from fake_news import split as sp


@pytest.fixture
def rows() -> pd.DataFrame:
    # one row per drop reason, plus kept rows
    return pd.DataFrame(
        {
            "label": [1, 1, 0, 1, 1, 0, 1, 0, 0, 1],
            "blank_text": [True] + [False] * 9,
            "lang": ["unknown", "ru"] + ["en"] * 8,
            "near_dup_group": [-1, 1, 2, 2, 4, 4, 6, 7, 8, 9],
            "content_clean": ["", "privet", "a b", "a b c", "same", "same", "x y",
                              "", "unique text", "unique text"],
        }
    )


def test_drop_reasons_mixed_group_drops_all_members(rows: pd.DataFrame) -> None:
    # group 2 has labels 0 and 1: both rows go, before the near-dup rule can keep one
    r = sp.drop_reasons(rows)
    assert r[2] == r[3] == "mixed_label_group"


def test_drop_reasons_exact(rows: pd.DataFrame) -> None:
    rows = rows.copy()
    rows.loc[3, "label"] = 0  # make group 2 single-label
    r = sp.drop_reasons(rows)
    assert r.tolist() == [
        "blank_text", "non_english", "", "near_dup_copy",
        "mixed_label_group", "mixed_label_group", "", "empty_after_cleaning",
        "", "exact_dup_after_cleaning",
    ]


def test_drop_table_counts(rows: pd.DataFrame) -> None:
    rows = rows.copy()
    rows.loc[3, "label"] = 0
    t = sp.drop_table(sp.drop_reasons(rows), rows["label"], {0: "real", 1: "fake"})
    assert t.loc["kept", "total"] == 3
    assert t["total"].sum() == len(rows)
    assert list(t.index)[-1] == "kept"


def test_singleton_groups() -> None:
    g = sp.singleton_groups(pd.Series([5, -1, 5, -1]))
    assert g[0] == g[2] and g[1] != g[3] and (g >= 0).all()


def test_grouped_stratified_split_keeps_groups_and_ratios() -> None:
    rng = np.random.default_rng(0)
    n = 2000
    groups = pd.Series(np.arange(n))
    groups[:100] = groups[:100] // 2  # fifty groups of 2 rows (like the real data)
    labels = pd.Series(rng.integers(0, 2, n))
    labels[:100] = groups[:100] % 2  # one label per group
    s = sp.grouped_stratified_split(groups, labels, test_size=0.15, val_size=0.15, seed=42)
    assert sp.groups_crossing_splits(groups, s) == 0
    share = s.value_counts(normalize=True)
    assert abs(share["test"] - 0.15) < 0.02 and abs(share["val"] - 0.15) < 0.02
    # stratified: class share almost the same in every split
    by = labels.groupby(s).mean()
    assert by.max() - by.min() < 0.03
    # reproducible
    s2 = sp.grouped_stratified_split(groups, labels, test_size=0.15, val_size=0.15, seed=42)
    assert s.equals(s2)


def test_source_groups_priority() -> None:
    cols = [c for _, cs in sp.SOURCE_RULES for c in cs]
    flags = pd.DataFrame(False, index=range(3), columns=cols)
    flags.loc[0, ["reuters_tag", "featured_image"]] = True  # reuters wins (first rule)
    flags.loc[1, "title_media_tag"] = True
    assert sp.source_groups(flags).tolist() == ["reuters", "title_tag", "other"]


def test_source_split_holds_out_and_excludes_shared_groups() -> None:
    sources = pd.Series(["nyt", "nyt", "reuters", "reuters", "other", "other"] * 20)
    groups = pd.Series(np.arange(len(sources)))
    groups[2] = groups[0]  # a reuters row that is a near-copy of a test (nyt) row
    labels = pd.Series([0, 0, 0, 0, 1, 1] * 20)
    s = sp.source_split(sources, groups, labels, ["nyt"], val_size=0.2, seed=0)
    assert (s[sources.eq("nyt")] == "test").all()
    assert s[2] == "excluded"
    assert set(s[~sources.eq("nyt")].unique()) <= {"train", "val", "excluded"}
    assert sp.groups_crossing_splits(groups, s) == 0


def test_source_split_unknown_source() -> None:
    s = pd.Series(["nyt", "other"])
    with pytest.raises(ValueError):
        sp.source_split(s, pd.Series([0, 1]), pd.Series([0, 1]), ["bbc"], 0.2, 0)


def test_split_summary() -> None:
    t = sp.split_summary(pd.Series(["train", "train", "test"]), pd.Series([0, 1, 1]),
                         {0: "real", 1: "fake"})
    assert t.loc["train", "rows"] == 2 and t.loc["test", "% fake"] == 100.0


def test_plot_split_balance(tmp_path) -> None:
    t = sp.split_summary(pd.Series(["train", "val", "test"] * 4), pd.Series([0, 1] * 6),
                         {0: "real", 1: "fake"})
    p = sp.plot_split_balance({"random": t}, ["real", "fake"], tmp_path / "s.png")
    assert p.is_file()
