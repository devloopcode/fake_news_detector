"""Leakage audit: measure shortcuts that let a model "cheat".

A *shortcut* is a pattern that predicts the label in this dataset without having
anything to do with whether an article is misinformation: an agency tag such as
``(Reuters)``, a photo credit, a website name in the title, a formatting quirk
of one scraper, and so on.

Nothing here modifies data. Every function returns measurements.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- pattern catalogue


@dataclass(frozen=True)
class Pattern:
    """A regex to search for in one text field.

    Attributes:
        name: Short identifier, used as a column name.
        field: Which column to search ("text" or "title").
        regex: Python regular expression.
        group: Category used to group patterns in reports.
        description: Plain-language explanation.
    """

    name: str
    field: str
    regex: str
    group: str
    description: str


# Patterns were chosen after looking at the most frequent first/last words of texts
# and the most frequent title suffixes (see notebook 02, section 3).
PATTERNS: list[Pattern] = [
    # --- source names / bylines / agency tags inside the text
    Pattern("reuters_tag", "text", r"\(Reuters\)", "source",
            "Agency tag '(Reuters)' anywhere in the text"),
    Pattern("reuters_dateline_start", "text", r"^\s*[A-Z][A-Za-z .,'/-]{0,40}\(Reuters\)\s*-",
            "source", "Text starts with a dateline like 'WASHINGTON (Reuters) -'"),
    Pattern("mentions_reuters", "text", r"(?i)reuters", "source",
            "The word 'Reuters' anywhere (any case)"),
    Pattern("mentions_nytimes", "text", r"(?i)new york times|nytimes", "source",
            "'New York Times' or 'nytimes' in the text"),
    Pattern("mentions_breitbart", "text", r"(?i)breitbart", "source",
            "'Breitbart' in the text"),
    Pattern("mentions_21wire", "text", r"(?i)21st century wire|21wire", "source",
            "'21st Century Wire' / '21WIRE' in the text"),
    # --- photo credits and media boilerplate
    Pattern("getty_images", "text", r"Getty Images", "boilerplate",
            "Photo credit 'Getty Images'"),
    Pattern("featured_image", "text", r"(?i)featured image", "boilerplate",
            "Phrase 'Featured image' (photo credit line)"),
    Pattern("screen_capture", "text", r"(?i)screen ?(?:capture|grab|shot)", "boilerplate",
            "'screen capture' / 'screengrab' / 'screenshot'"),
    Pattern("twitter_handle", "text", r"(?<![\w.])@\w{2,}", "boilerplate",
            "A Twitter-style handle like '@name'"),
    Pattern("pic_twitter", "text", r"pic\.twitter\.com", "boilerplate",
            "Embedded tweet link 'pic.twitter.com'"),
    # --- URLs
    Pattern("url_in_text", "text", r"(?i)https?://|www\.|bit\.ly/", "url",
            "A URL (http://, www., bit.ly/) in the text"),
    Pattern("url_in_title", "title", r"(?i)https?://|www\.|\.com\b", "url",
            "A URL or '.com' in the title"),
    # --- formatting fingerprints (how the text was scraped/stored)
    Pattern("lost_apostrophe_s", "text", r"\b[A-Za-z]{2,} s\b", "formatting",
            "Apostrophe dropped before s: 'Trump s', 'Ireland s'"),
    Pattern("lost_apostrophe_t", "text",
            r"\b(?:don|isn|doesn|didn|can|won|wasn|aren|couldn|wouldn|shouldn) t\b",
            "formatting", "Apostrophe dropped in negations: 'don t', 'isn t'"),
    Pattern("curly_quotes_text", "text", r"[\u201c\u201d\u2018\u2019]", "formatting",
            "Typographic (curly) quotes in the text"),
    # --- title giveaways
    Pattern("title_suffix_nyt", "title", r"-\s*The New York Times\s*$", "title",
            "Title ends with '- The New York Times'"),
    Pattern("title_suffix_breitbart", "title", r"-\s*Breitbart\s*$", "title",
            "Title ends with '- Breitbart'"),
    Pattern("title_any_source_suffix", "title", r"\s[-|\u2013\u2014]\s[^-|\u2013\u2014]{2,40}$",
            "title", "Title ends with ' - Something' or ' | Something' (site name)"),
    Pattern("title_allcaps_3", "title", r"\b[A-Z]{2,}\b(?:\W+\b[A-Z]{2,}\b){2,}", "title",
            "Title has 3+ consecutive ALL-CAPS words"),
    Pattern("title_media_tag", "title", r"(?i)[\[(](?:video|watch|image|images|tweet|tweets|photo|photos)[\])]",
            "title", "Title has a tag like '[VIDEO]' or '(WATCH)'"),
    Pattern("title_exclamation", "title", r"!", "title", "Title contains '!'"),
    # --- dates mentioned in the text (there is no date column)
    Pattern("year_2015", "text", r"\b2015\b", "date", "Text mentions 2015"),
    Pattern("year_2016", "text", r"\b2016\b", "date", "Text mentions 2016"),
    Pattern("year_2017", "text", r"\b2017\b", "date", "Text mentions 2017"),
    Pattern("year_2018", "text", r"\b2018\b", "date", "Text mentions 2018"),
]


def compute_flags(df: pd.DataFrame, patterns: Iterable[Pattern] = PATTERNS) -> pd.DataFrame:
    """Return a boolean DataFrame: one column per pattern, True where it matches.

    Missing titles/texts are treated as empty strings (they never match).
    """
    cache: dict[str, pd.Series] = {}
    flags = {}
    for p in patterns:
        if p.field not in cache:
            cache[p.field] = df[p.field].fillna("").astype(str)
        flags[p.name] = cache[p.field].str.contains(p.regex, regex=True)
    return pd.DataFrame(flags, index=df.index)


def pattern_rates(flags: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Measure each flag: how often it appears per label and how "pure" it is.

    Columns of the result:
        n_matches:      rows where the flag is True
        pct_label_<k>:  % of rows with label k that have the flag
        purity:         among rows with the flag, share belonging to its majority label
        majority_label: the label most rows with the flag have
    """
    rows = []
    label_values = sorted(labels.unique())
    for col in flags.columns:
        f = flags[col].astype(bool)
        n = int(f.sum())
        row: dict[str, object] = {"pattern": col, "n_matches": n}
        for k in label_values:
            row[f"pct_label_{k}"] = 100 * float(f[labels == k].mean())
        if n:
            counts = labels[f].value_counts()
            row["majority_label"] = int(counts.idxmax())
            row["purity"] = float(counts.max() / n)
        else:
            row["majority_label"] = None
            row["purity"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("pattern")


def shortcut_coverage(
    flags: pd.DataFrame,
    labels: pd.Series,
    min_purity: float = 0.99,
    min_count: int = 100,
) -> dict[str, object]:
    """How much of the dataset can be labelled by near-perfect shortcut rules alone.

    A flag counts as a *shortcut rule* if it matches at least ``min_count`` rows
    and at least ``min_purity`` of them share one label. Each covered row is given
    the majority vote of the rules that fire on it.

    Returns:
        Dict with the rules used, the share of rows covered (overall and per label),
        and the accuracy of the rules on the rows they cover.
    """
    rates = pattern_rates(flags, labels)
    rules = rates[(rates["n_matches"] >= min_count) & (rates["purity"] >= min_purity)]
    if rules.empty:
        return {"rules": [], "coverage_pct": 0.0, "coverage_pct_by_label": {}, "rule_accuracy": np.nan}

    votes = np.zeros(len(flags))
    fired = np.zeros(len(flags), dtype=int)
    for name, r in rules.iterrows():
        f = flags[name].to_numpy(dtype=bool)
        votes += np.where(f, 1 if r["majority_label"] == 1 else -1, 0)
        fired += f
    covered = fired > 0
    pred = (votes > 0).astype(int)
    tie = covered & (votes == 0)
    ok = covered & ~tie
    y = labels.to_numpy()
    return {
        "rules": list(rules.index),
        "n_covered": int(covered.sum()),
        "coverage_pct": 100 * float(covered.mean()),
        "coverage_pct_by_label": {
            int(k): 100 * float(covered[y == k].mean()) for k in sorted(np.unique(y))
        },
        "n_ties": int(tie.sum()),
        "rule_accuracy": float((pred[ok] == y[ok]).mean()) if ok.any() else np.nan,
    }


# ---------------------------------------------------------------- duplicates


_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize_for_dedup(text: object) -> str:
    """Lowercase and keep only letters/digits, separated by single spaces.

    Two texts that differ only in case, punctuation or spacing become identical.
    Example: ``"Hello,  World!"`` -> ``"hello world"``.
    """
    if not isinstance(text, str):
        return ""
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def cross_label_duplicates(keys: pd.Series, labels: pd.Series) -> dict[str, int]:
    """Count keys (e.g. normalized texts or titles) seen with more than one label.

    Empty keys are ignored.

    Returns:
        ``n_keys_duplicated``: distinct keys appearing more than once
        ``n_rows_in_duplicates``: rows whose key appears more than once
        ``n_keys_cross_label``: distinct keys appearing with 2+ labels
        ``n_rows_cross_label``: rows whose key appears with 2+ labels
    """
    valid = keys.fillna("").astype(str).str.strip().ne("")
    k, y = keys[valid], labels[valid]
    counts = k.value_counts()
    n_labels = y.groupby(k).nunique()
    cross = n_labels[n_labels > 1].index
    return {
        "n_keys_duplicated": int((counts > 1).sum()),
        "n_rows_in_duplicates": int(k.isin(counts[counts > 1].index).sum()),
        "n_keys_cross_label": int(len(cross)),
        "n_rows_cross_label": int(k.isin(cross).sum()),
    }


def word_shingles(text: str, k: int = 5) -> set[str]:
    """Return the set of k-word "shingles" (overlapping word sequences) of a text.

    Example with k=3: ``"a b c d"`` -> ``{"a b c", "b c d"}``.
    Texts shorter than k words give one shingle (the whole text).
    """
    words = normalize_for_dedup(text).split()
    if not words:
        return set()
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def near_duplicate_groups(
    texts: pd.Series,
    threshold: float = 0.8,
    num_perm: int = 128,
    shingle_k: int = 5,
    seed: int = 42,
) -> pd.Series:
    """Group texts that are near-duplicates using MinHash + LSH.

    MinHash builds a short "signature" per text such that the share of equal
    signature entries estimates the Jaccard similarity of the two shingle sets.
    LSH (locality-sensitive hashing) then finds candidate pairs quickly without
    comparing all ~2.6 billion pairs. Candidates are kept only if their estimated
    Jaccard similarity is >= ``threshold``. Connected pairs form a group.

    Args:
        texts: Series of texts (index is kept in the output).
        threshold: Minimum estimated Jaccard similarity of shingle sets.
        num_perm: Signature length (more = more accurate, slower).
        shingle_k: Words per shingle.
        seed: Seed for the MinHash hash functions.

    Returns:
        Series aligned with ``texts``: a group id per text (the smallest position in
        its group), or -1 for blank texts.
    """
    from datasketch import MinHash, MinHashLSH

    n = len(texts)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    sigs: dict[int, MinHash] = {}
    blank = np.zeros(n, dtype=bool)
    for pos, text in enumerate(texts.tolist()):
        sh = word_shingles(text, shingle_k)
        if not sh:
            blank[pos] = True
            continue
        m = MinHash(num_perm=num_perm, seed=seed)
        m.update_batch([s.encode("utf-8") for s in sh])
        for other in lsh.query(m):
            if m.jaccard(sigs[other]) >= threshold:
                union(pos, other)
        lsh.insert(pos, m)
        sigs[pos] = m

    groups = np.array([find(i) for i in range(n)])
    groups[blank] = -1
    return pd.Series(groups, index=texts.index, name="near_dup_group")


def summarize_groups(groups: pd.Series, labels: pd.Series) -> dict[str, int]:
    """Summarize near-duplicate groups: sizes and groups that mix labels."""
    g = groups[groups >= 0]
    y = labels[g.index]
    sizes = g.value_counts()
    multi = sizes[sizes > 1].index
    n_labels = y.groupby(g).nunique()
    mixed = n_labels[n_labels > 1].index
    return {
        "n_texts": int(len(g)),
        "n_groups": int(len(sizes)),
        "n_groups_size_gt1": int(len(multi)),
        "n_texts_in_groups_size_gt1": int(g.isin(multi).sum()),
        "n_redundant_texts": int(len(g) - len(sizes)),  # texts beyond the first of each group
        "n_groups_mixed_labels": int(len(mixed)),
        "n_texts_in_mixed_groups": int(g.isin(mixed).sum()),
    }


# ---------------------------------------------------------------- boilerplate


def edge_ngrams(
    texts: pd.Series, labels: pd.Series, n_words: int = 4, where: str = "start", top: int = 20
) -> pd.DataFrame:
    """Most frequent first (or last) ``n_words`` words of the texts, counted per label.

    Repeated openings/endings across many documents are usually boilerplate
    (datelines, sign-offs, photo credits) rather than content.
    """
    words = texts.fillna("").astype(str).str.split()
    edge = words.str[:n_words] if where == "start" else words.str[-n_words:]
    key = edge.str.join(" ")
    keep = key.str.strip().ne("")
    table = pd.crosstab(key[keep], labels[keep])
    table.columns = [f"label_{c}" for c in table.columns]
    table["total"] = table.sum(axis=1)
    return table.sort_values("total", ascending=False).head(top)


def title_suffix_table(titles: pd.Series, labels: pd.Series, top: int = 20) -> pd.DataFrame:
    """Most frequent site-name suffixes in titles (' - Site' or ' | Site'), per label."""
    suffix = titles.fillna("").str.extract(r"\s[-|\u2013\u2014]\s([^-|\u2013\u2014]{2,40})$")[0].str.strip()
    keep = suffix.notna()
    table = pd.crosstab(suffix[keep], labels[keep])
    table.columns = [f"label_{c}" for c in table.columns]
    table["total"] = table.sum(axis=1)
    return table.sort_values("total", ascending=False).head(top)


# ---------------------------------------------------------------- chart


def plot_pattern_rates(
    rates: pd.DataFrame, path: Path, label_names: dict[int, str], title: str
) -> Path:
    """Horizontal grouped bar chart: % of each label matching each pattern."""
    r = rates.iloc[::-1]  # first pattern at the top
    y = np.arange(len(r))
    h = 0.4
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(r) + 1.5))
    for i, (k, name) in enumerate(sorted(label_names.items())):
        ax.barh(y + (i - 0.5) * h, r[f"pct_label_{k}"], height=h, label=f"{name} (label {k})")
    ax.set_yticks(y)
    ax.set_yticklabels(r.index, fontsize=8)
    ax.set_xlabel("% of articles in the class containing the pattern")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
