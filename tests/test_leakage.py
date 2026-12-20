"""Tests for fake_news.leakage."""

import re
from pathlib import Path

import pandas as pd
import pytest

from fake_news import leakage as lk


@pytest.fixture
def toy() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "title": [
                "Talks collapse - The New York Times",
                "Markets rise",
                "SHOCKING VIDEO EXPOSES THEM [VIDEO]",
                "You won t believe this!",
                None,
            ],
            "text": [
                "WASHINGTON (Reuters) - Officials said on Monday the talks had failed.",
                "LONDON (Reuters) - Shares rose in 2017.",
                "Trump s team don t care. Featured image via Getty Images",
                "Read more at http://example.com @someone",
                "",
            ],
            "label": [0, 0, 1, 1, 1],
        }
    )


def test_all_pattern_regexes_compile() -> None:
    for p in lk.PATTERNS:
        re.compile(p.regex)
        assert p.field in {"text", "title"}


def test_compute_flags_known_matches(toy: pd.DataFrame) -> None:
    f = lk.compute_flags(toy)
    assert f["reuters_tag"].tolist() == [True, True, False, False, False]
    assert f["reuters_dateline_start"].tolist() == [True, True, False, False, False]
    assert f["getty_images"].tolist() == [False, False, True, False, False]
    assert f["lost_apostrophe_s"][2] and f["lost_apostrophe_t"][2]
    assert f["url_in_text"][3] and f["twitter_handle"][3]
    assert f["title_suffix_nyt"][0] and f["title_any_source_suffix"][0]
    assert f["title_allcaps_3"][2] and f["title_media_tag"][2]
    assert f["title_exclamation"][3]
    assert f["year_2017"][1]
    assert not f.iloc[4].any()  # missing title, blank text -> no match


def test_pattern_rates(toy: pd.DataFrame) -> None:
    f = lk.compute_flags(toy)
    r = lk.pattern_rates(f, toy["label"])
    assert r.loc["reuters_tag", "pct_label_0"] == 100
    assert r.loc["reuters_tag", "pct_label_1"] == 0
    assert r.loc["reuters_tag", "purity"] == 1.0
    assert r.loc["reuters_tag", "majority_label"] == 0
    assert pd.isna(r.loc["year_2018", "purity"])


def test_shortcut_coverage(toy: pd.DataFrame) -> None:
    f = lk.compute_flags(toy)
    cov = lk.shortcut_coverage(f, toy["label"], min_purity=0.99, min_count=1)
    assert "reuters_tag" in cov["rules"]
    assert cov["n_covered"] == 4  # every row except the empty one
    assert cov["rule_accuracy"] == 1.0


def test_normalize_for_dedup() -> None:
    assert lk.normalize_for_dedup("Hello,  World!") == "hello world"
    assert lk.normalize_for_dedup(None) == ""


def test_cross_label_duplicates() -> None:
    keys = pd.Series(["a", "a", "b", "b", "c", ""])
    labels = pd.Series([0, 1, 0, 0, 1, 1])
    out = lk.cross_label_duplicates(keys, labels)
    assert out == {
        "n_keys_duplicated": 2,
        "n_rows_in_duplicates": 4,
        "n_keys_cross_label": 1,
        "n_rows_cross_label": 2,
    }


def test_word_shingles() -> None:
    assert lk.word_shingles("a b c d", k=3) == {"a b c", "b c d"}
    assert lk.word_shingles("a b", k=3) == {"a b"}
    assert lk.word_shingles("", k=3) == set()


def test_near_duplicate_groups_finds_edited_copy() -> None:
    base = " ".join(f"word{i}" for i in range(200))
    edited = base + " extra footer"  # nearly the same text
    other = " ".join(f"other{i}" for i in range(200))
    texts = pd.Series([base, edited, other, ""])
    g = lk.near_duplicate_groups(texts, threshold=0.8, num_perm=128, seed=1)
    assert g[0] == g[1]
    assert g[2] != g[0]
    assert g[3] == -1
    s = lk.summarize_groups(g, pd.Series([0, 1, 0, 1]))
    assert s["n_groups_mixed_labels"] == 1
    assert s["n_redundant_texts"] == 1


def test_edge_ngrams_and_suffixes(toy: pd.DataFrame) -> None:
    t = lk.edge_ngrams(toy["text"], toy["label"], n_words=2, where="start")
    assert t.loc["WASHINGTON (Reuters)", "label_0"] == 1
    s = lk.title_suffix_table(toy["title"], toy["label"])
    assert s.loc["The New York Times", "label_0"] == 1


def test_plot_pattern_rates(toy: pd.DataFrame, tmp_path: Path) -> None:
    r = lk.pattern_rates(lk.compute_flags(toy), toy["label"])
    p = lk.plot_pattern_rates(r, tmp_path / "x.png", {0: "real", 1: "fake"}, "t")
    assert p.is_file()
