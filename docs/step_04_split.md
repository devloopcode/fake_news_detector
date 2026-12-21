# Step 4: Row filtering and splits

## Goal

1. Drop the rows you approved removing in step 2 (R1–R4), plus the two kinds of
   duplicate that step 3 created.
2. Split the remaining articles into **train / validation / test** so that:
   - the test set is used **once**, at the very end;
   - near-duplicate texts never sit on both sides (R6);
   - both classes keep the same proportions in every split.
3. Build a second, **harder** split where the test set is made of whole sources the
   model never saw in training.

> A fake news classifier learns patterns of style, source and topic in *this* dataset.
> It does not check facts.

---

## Concepts

### 1. Train, validation, test

- **Train**: the model learns its weights from it.
- **Validation**: used to compare models and choose settings (e.g. lemmatization on/off,
  the regularization strength C). Every time you look at it to make a choice, it becomes
  a little less "unseen".
- **Test**: looked at **once**, after every choice is made, to estimate performance on
  new data.

**Tiny example.** If you try 50 settings and keep the one with the best *test* score,
that score is optimistic: you selected it partly by luck on those particular articles.

### 2. Stratified split

Shuffling at random can leave the test set with, say, 46% fake instead of 44%.
**Stratifying** splits each class separately so every split keeps the same class shares.
With 61k rows the difference is small, but it's free and makes splits comparable.

### 3. Grouped split

Some rows must stay together. Here: texts that are near-duplicates. If one version is in
train and a rewritten version is in test, the model is partly graded on memory.
A **grouped split** assigns whole groups to a split, never single rows.

**Tiny example.** Two articles share a headline and 60% of their sentences. As one group,
both go to train or both go to test.

### 4. Why filter and deduplicate *before* splitting

If you split first, both copies of a story can end up on different sides, and
removing duplicates afterwards can't undo that. (Step 2, question 2.)

### 5. Distribution shift and source-disjoint evaluation

A random split measures performance on articles **from the same sites** the model was
trained on. In real use, articles come from sites it has never seen. That's a
**distribution shift**. A **source-disjoint** test set (no source on both sides)
estimates it: a big drop from the random-split score means the model learned sources,
not misinformation.

---

## What I did

| File | What it contains |
|------|------------------|
| `src/fake_news/split.py` | `drop_reasons`, `drop_table`, `singleton_groups`, `grouped_stratified_split`, `SOURCE_RULES`, `source_groups`, `source_split`, `split_summary`, `groups_crossing_splits`, `plot_split_balance`. |
| `tests/test_split.py` | 10 tests: one per drop rule, mixed groups dropped whole, groups never cross splits, ratios and stratification, reproducibility, source hold-out + exclusion, unknown source error, chart. |
| `notebooks/04_split.ipynb` | Filtering, grouping, both splits, chart, save (executed). |
| `configs/config.yaml` | `split:` now has `group_threshold: 0.5`, `source_test_groups`, `splits_file`. |
| `data/processed/splits.parquet` | All 72,134 rows: `row_id`, `label`, `drop_reason`, `split_group`, `source_group`, `split_random`, `split_source` (git-ignored). |
| `reports/metrics/step04_split.json` | All numbers below. |
| `reports/figures/step04_split_sizes.png` | Rows per class in each split. |

Loading a split in later steps:

```python
clean = pd.read_parquet(PROCESSED / "clean.parquet")
splits = pd.read_parquet(PROCESSED / "splits.parquet")
data = clean.merge(splits[["row_id", "split_random", "split_source"]], on="row_id")
train = data[data["split_random"] == "train"]
```

### Key lines explained

**One reason per dropped row** (`drop_reasons`):

```python
def mark(mask, name):
    reason[mask & reason.eq("")] = name
```

Rules run in a fixed order and only mark rows that don't have a reason yet, so the
counts add up exactly to the number of dropped rows.

**Mixed groups go before copies.** `mark(mixed, ...)` runs before
`mark(groups.duplicated(keep="first"), ...)`. Otherwise the near-duplicate rule would
keep the first member of a mixed-label group, and we'd keep one of two contradictory
labels at random (R3 says drop them all).

**Splitting groups, not rows** (`grouped_stratified_split`):

```python
g_label = labels.groupby(groups).agg(lambda s: s.value_counts().idxmax())
rest, test = train_test_split(g_ids, test_size=test_size, stratify=g_label, random_state=seed)
train, val = train_test_split(rest, test_size=val_size / (1 - test_size), ...)
```

Each group gets its majority label, then `train_test_split` splits the **group ids**,
stratified on that label. The second split uses `0.15 / 0.85` so validation is 15% of
the *total*, not 15% of what's left.

**Source groups** (`source_groups`): the first rule in `SOURCE_RULES` that fires on the
raw-text flags from step 2 wins (`reuters` → `nyt` → `breitbart` → `21wire` →
`featured_image` → `title_tag`), else `other`.

---

## Results (real numbers from this run)

### A. Rows dropped

| Reason | Real | Fake | Total |
|---|---|---|---|
| blank text (R1) | 1 | 782 | 783 |
| non-English (R4) | 3 | 563 | 566 |
| mixed-label near-dup group (R3) | 7 | 13 | 20 |
| near-duplicate copy (R2) | 719 | 8,938 | 9,657 |
| empty after cleaning (step 3) | 0 | 6 | 6 |
| exact duplicate after cleaning (step 3) | 0 | 1 | 1 |
| **kept** | **34,298** | **26,803** | **61,101** (84.70%) |

The counts differ slightly from step 2's estimates (e.g. 9,657 vs 9,698 copies) because
here each row is counted once, under its first reason.

**The class balance changed**: from 48.56% real / 51.44% fake to **56.13% real / 43.87%
fake**. Duplicates were mostly fake (93% of the copies), so the fake class shrank the most.
That's still mildly balanced, but it means **accuracy alone can mislead**: always predicting
"real" now scores 56%. From step 5 on we report F1 per class and macro-F1 too.

### B. Split groups (Jaccard ≥ 0.5 on cleaned text, 40 s)

| | Value |
|---|---|
| Groups | 60,515 |
| Groups with 2+ texts | 449 (1,035 texts) |
| Largest group | 20 texts |
| Groups with both labels | 20 (41 texts) |

The looser threshold catches rewritten versions of a story that the 0.8 threshold used for
deletion missed. Example of a mixed group: *"trump cuts off fundraising events for
republican party"* appears once as real and once as fake. These stay in the data (they are
different texts, not copies), but each pair is kept in one split.

### C. Random split (grouped, stratified)

`reports/figures/step04_split_sizes.png`

| Split | Real | Fake | Rows | % of rows | % fake |
|---|---|---|---|---|---|
| train | 23,998 | 18,769 | 42,767 | 69.99 | 43.89 |
| val | 5,147 | 4,016 | 9,163 | 15.00 | 43.83 |
| test | 5,153 | 4,018 | 9,171 | 15.01 | 43.81 |

- Groups crossing splits: **0**.
- Median length per split is nearly identical (real ≈ 442–446 words, fake ≈ 397–399),
  so the three splits look alike.

### D. Source split (held-out sources)

Approximate source groups among kept rows:

| Source group | Real | Fake |
|---|---|---|
| reuters | 20,737 | 12 |
| nyt | 6,221 | 0 |
| breitbart | 2,329 | 1 |
| 21wire | 0 | 746 |
| featured_image (Getty/"Featured image" sites) | 5 | 8,836 |
| title_tag (`[VIDEO]`-style sites) | 2 | 3,387 |
| other | 5,004 | 13,821 |

Test = **NYT + Breitbart** (real) and **featured_image** sites (fake):

| Split | Real | Fake | Rows | % of rows | % fake |
|---|---|---|---|---|---|
| train | 21,882 | 15,279 | 37,161 | 60.82 | 41.12 |
| val | 3,861 | 2,679 | 6,540 | 10.70 | 40.96 |
| test | 8,555 | 8,837 | 17,392 | 28.46 | 50.81 |
| excluded | 0 | 8 | 8 | 0.01 | – |

- Groups crossing splits: **0**. The 8 excluded rows are other-source articles that are
  near-duplicates of a held-out article (the same story re-posted), so they can be in
  neither training nor test.
- Training sees real articles from **Reuters and "other"** only, and fake articles from
  **21WIRE, title-tag sites and "other"**. The test asks: does what the model learned
  transfer to *different* outlets?

**Why these sources.** One choice for each class, large enough for a stable estimate
(8.5k vs 8.8k, almost balanced), while leaving most data for training. Holding out
Reuters instead (step 2's first idea) would remove 60% of the real class from training.
You can change `source_test_groups` in the config.

**Caveat.** These groups are *approximate*. They come from fingerprints, so an article from
a featured_image site that had no credit line is in "other" and may be in training. The
source split is therefore a bit easier than a true source-disjoint split. It's still much
harder than the random one.

---

## Decisions (this step)

| Choice | Why | Rejected |
|---|---|---|
| Drop order: blank → non-English → mixed group → copy → empty → exact dup | Each row counted once; mixed groups dropped whole (R3) | Independent masks (double counting) |
| Keep the first row of each near-dup group (file order) | Deterministic and simple | Keeping the longest/"best" version (subjective) |
| Keep `lang == "unknown"` (49 rows) | Too short for langdetect, not shown to be non-English | Dropping them |
| 70 / 15 / 15, stratified by label | Standard; enough validation data (9k) to compare models | 80/10/10 (noisier validation) |
| Group again at Jaccard ≥ 0.5 on cleaned text | Rewritten stories stay on one side; no giant groups (max 20) | Only the 0.8 groups from step 2 (now all singletons after dedup) |
| Source split: test = NYT + Breitbart + featured_image sites | Balanced, large test; keeps Reuters for training | Reuters vs non-Reuters (leaves too little real data to train) |
| Exclude other-source rows that are near-dups of test rows | Prevents leakage into the source test | Keeping them in train |
| Save all rows with a `drop_reason` | Every decision traceable by `row_id` | Saving only kept rows |

---

## Limits, and what industry uses today

- **No date column**, so no time-based split ("train on 2016, test on 2017"), which is
  the usual way to test robustness to new events.
- Source groups are inferred, not given. A dataset with a real `source`/`domain` column
  (e.g. NELA-GT, FakeNewsNet) allows true source-disjoint splits.
- The test sets are used **once**. Until step 10, all choices are made on validation.
- **Industry / research practice:** scikit-learn has `GroupKFold`/`StratifiedGroupKFold`
  for grouped cross-validation. Benchmarks for robustness report *in-distribution* and
  *out-of-distribution* scores side by side (e.g. WILDS). For fake news specifically,
  cross-dataset evaluation (train on one dataset, test on another) is the most common
  stress test.

---

## Check your understanding

1. Why do we split **group ids** instead of rows?
2. After filtering, always predicting "real" scores 56.13% accuracy. What does that mean
   for how we report results?
3. Why are 8 rows "excluded" from the source split instead of being put in training?
4. If the model scores 99% on the random test set and 75% on the source test set, what
   does the gap suggest?

<details>
<summary>Answers</summary>

1. Splitting rows could put two members of a group (near-copies of the same story) on
   different sides. Then the test score partly measures memory of the training copy.
   Splitting group ids puts every member of a group on the same side.
2. Accuracy has a 56% floor for a useless model, so we compare against that baseline and
   also report precision/recall/F1 per class and macro-F1, which treat both classes equally.
3. They are near-duplicates of held-out articles (the same story re-posted on another
   site). In training they would show the model the test stories, which defeats the
   purpose of holding sources out.
4. Much of the 99% comes from patterns specific to the training sites (style, topics,
   remaining fingerprints) that don't transfer to new outlets. The 75% is a more honest
   estimate for unseen sites, and the gap is what the model card should report.

</details>

---

## Exercise

Change `source_test_groups` in the config to `[reuters, featured_image]` and rerun the
notebook (it takes about a minute). Then:

1. How many **real** training rows are left? What share of the real class is that?
2. Is the new test set balanced?
3. In 2–3 sentences: which version would you use, and why? (There's no single right answer.)

Put the config back to `[nyt, breitbart, featured_image]` and rerun when you're done, so
later steps use the same split.
