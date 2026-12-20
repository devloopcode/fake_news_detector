# Step 2: Leakage audit

## Goal

Find every shortcut a model could use to tell the classes apart **without** learning
anything about misinformation, and measure how strong each one is. Nothing is changed
in this step. It ends with a removal proposal that waits for your decision.

Labels (confirmed by you): **0 = real, 1 = fake**.

> A fake news classifier learns patterns of style, source and topic in *this* dataset.
> It does not check facts. This step shows that a large part of this dataset can be
> classified from **source fingerprints alone**.

---

## Concepts

### 1. Data leakage

**What it is.** Information gets into training that lets the model "know" the answer
in a way that won't be available, or won't mean the same thing, in real use.

**Why it matters.** The model reports 99% accuracy, you deploy it, and it fails, because
what it learned was "Reuters articles are real", not "how misinformation reads".

**Tiny example.** A spam filter trained on emails where every spam email was forwarded
by the same person learns that person's signature. On new emails it's useless.

### 2. Shortcut learning (spurious correlations)

**What it is.** A model picks the *easiest* pattern that separates the classes, even
if it's irrelevant to the task. A famous example: an image classifier that detected
"wolf" from the snowy background, not from the animal.

**Why it matters.** Gradient descent doesn't care *why* a feature works. If
`"(Reuters)"` predicts "real" 99.92% of the time, a linear model will give it a large
weight.

### 3. Why fake news datasets are known for leakage

Most fake news datasets are **labelled by source, not by article**. Researchers scrape
"reliable" sites (e.g. Reuters, NYT) for one class and sites flagged as unreliable for
the other. Every article inherits its site's label. So:

- each class carries its sites' **house style**: datelines, photo credits, sign-offs,
  title formats, even how the scraper stored apostrophes;
- topics and time periods differ by class (different sites, collected at different times);
- some labels are debatable for individual articles (you'll see below that *every*
  Breitbart article is in the "real" class).

WELFake is a merge of four earlier datasets (Kaggle, McIntire, Reuters, BuzzFeed), so it
inherits each one's fingerprints. Several studies have shown that models trained on
such data drop sharply when tested on articles from *new* sources.

### 4. Purity and coverage

For a pattern (say, "text contains `(Reuters)`"):

- **coverage**: how many articles have it (21,282 here);
- **purity**: among those, the share in the majority class (99.92% real).

A pattern that is both **high-coverage** and **high-purity** is a strong shortcut.

**Tiny example.** If 100 articles contain "Getty Images" and 99 are fake, purity = 0.99.

### 5. Near-duplicates, Jaccard similarity, MinHash and LSH

- **Shingles**: overlapping k-word sequences. `"the cat sat on"` with k = 3 →
  {"the cat sat", "cat sat on"}.
- **Jaccard similarity** of two sets = |A ∩ B| / |A ∪ B|. Two articles that share 80% of
  their shingles are almost the same text, perhaps with a different headline or footer.
- **MinHash**: computing the exact Jaccard similarity for all pairs of 72k articles is
  ~2.6 billion comparisons. MinHash compresses each shingle set into a 128-number
  *signature*. The probability that two signatures agree at a position **equals** their
  Jaccard similarity, so comparing signatures estimates it.
- **LSH (locality-sensitive hashing)**: puts signatures into buckets so that similar
  ones collide. You only compare items that share a bucket. That turns hours into
  41 seconds.

### 6. Boilerplate

Text that repeats across many documents because of the publishing system, not the
story: datelines (`WASHINGTON (Reuters) -`), photo credits
(`Featured image via Getty Images`), sign-offs (`Follow X on Twitter @...`),
membership banners (`BECOME A MEMBER @21WIRE.TV`).

---

## What I did

| File | What it contains |
|------|------------------|
| `src/fake_news/leakage.py` | `Pattern` + `PATTERNS` (26 regexes in 6 groups), `compute_flags`, `pattern_rates`, `shortcut_coverage`, `normalize_for_dedup`, `cross_label_duplicates`, `word_shingles`, `near_duplicate_groups` (MinHash+LSH+union-find), `summarize_groups`, `edge_ngrams`, `title_suffix_table`, `plot_pattern_rates`. |
| `tests/test_leakage.py` | 10 tests on hand-made examples (every regex compiles, known matches, a near-duplicate pair is grouped, coverage is computed correctly…). |
| `notebooks/02_leakage_audit.ipynb` | The full audit (executed). |
| `configs/config.yaml` | Added `label_names: {0: real, 1: fake}` and `positive_label: 1`. |
| `data/interim/near_dup_groups.csv` | Near-duplicate group per `row_id` (to keep groups in one split in step 4). |
| `data/interim/leakage_flags.csv` | All 32 True/False shortcut flags per `row_id`. |
| `reports/metrics/step02_leakage.json` | All numbers below. |
| `reports/figures/step02_shortcut_patterns.png` | Chart of every pattern by class. |

### Key lines explained

**Choosing patterns from the data, not from guesses.** Before writing regexes I listed
the most frequent first 3 words, last 4 words and title suffixes per class
(`edge_ngrams`, `title_suffix_table`). Repeated, single-class edges are boilerplate.

**One regex per shortcut** (`Pattern` dataclass), e.g.

```python
Pattern("reuters_dateline_start", "text",
        r"^\s*[A-Z][A-Za-z .,'/-]{0,40}\(Reuters\)\s*-", ...)
```

`^` anchors to the start of the text, `[A-Z][A-Za-z .,'/-]{0,40}` matches a city name
such as `MEXICO CITY` or `JACKSON, Ga.`, then the literal `(Reuters)` and a dash.

**Purity** (`pattern_rates`):

```python
counts = labels[f].value_counts()      # labels of the rows where the flag is True
row["purity"] = counts.max() / n
```

**Near-duplicate grouping** (`near_duplicate_groups`): for each text, query the LSH
index for candidates, keep those with estimated Jaccard ≥ 0.8, and **union** them
(union-find), so if A≈B and B≈C, all three get the same group id even if A and C
are less similar.

**Shortcut coverage** (`shortcut_coverage`): we keep "rules" = patterns with ≥ 100
matches and purity ≥ 0.99. Each article gets the majority vote of the rules that fire
on it, and we count how many articles get a vote and how often it's right. No model is
trained, so this doesn't use the future test set to choose anything. It only
describes the data.

---

## Results (real numbers from this run)

### A. Duplicates across classes

| Key | Distinct keys repeated | Rows involved | Keys with **both** labels | Rows with both labels |
|-----|-----|-----|-----|-----|
| exact text | 7,729 | 16,365 | 0 | 0 |
| normalized text | 7,990 | 16,920 | 0 | 0 |
| exact title | 8,349 | 17,578 | 4 | 10 |
| normalized title | 8,390 | 17,802 | 7 | 19 |

**Near-duplicates** (MinHash, 128 permutations, 5-word shingles, Jaccard ≥ 0.8, took 41 s):

| Measure | Value |
|---|---|
| Non-blank texts | 71,338 |
| Groups (one or more texts) | 61,640 |
| Groups with 2+ texts | 8,137 (17,835 texts) |
| **Redundant texts** (copies beyond the first of a group) | **9,698** (real: 723, fake: 8,975) |
| Groups that **mix labels** | **7** (20 texts) |

The mixed groups are the same story collected from two kinds of site. For example,
*"2006 Audio Emerges of Hillary Clinton Proposing Rigging Palestine Election"* appears
3 times as fake and once as real. A Reuters story, *"U.S. militia girds for trouble as
presidential election nears"*, appears once as real and twice as fake (re-posted on
another site). These are cases where the **same content gets different labels**
depending on where it was posted.

Duplicates are a problem in themselves: with a random split, a copy in train and a copy
in test means the model is graded on memorised text. This affects 24.19% of fake
articles (9,698 redundant copies in total).

### B. Shortcut patterns: `reports/figures/step02_shortcut_patterns.png`

(% of each class containing the pattern; purity = share of matches in the majority class)

| Group | Pattern | % real | % fake | Purity |
|---|---|---|---|---|
| source | `(Reuters)` in text | 60.71 | 0.04 | 0.9992 → real |
| source | text starts with `CITY (Reuters) -` | 55.96 | 0.00 | 1.0000 → real |
| source | "Reuters" anywhere | 61.79 | 1.77 | 0.9706 → real |
| source | "New York Times"/nytimes in text | 6.29 | 5.04 | 0.5407 (not a shortcut) |
| source | "Breitbart" in text | 5.17 | 3.85 | 0.5589 (not a shortcut) |
| source | "21st Century Wire"/21WIRE | 0.00 | 4.03 | 1.0000 → fake |
| boilerplate | "Getty Images" | 0.01 | 10.90 | 0.9988 → fake |
| boilerplate | "Featured image" | 0.00 | 22.63 | 0.9999 → fake |
| boilerplate | screen capture/grab/shot | 0.16 | 8.85 | 0.9829 → fake |
| boilerplate | `@handle` | 8.13 | 19.56 | 0.7182 |
| boilerplate | `pic.twitter.com` | 0.02 | 10.79 | 0.9983 → fake |
| url | URL in text | 0.69 | 13.03 | 0.9527 → fake |
| url | URL/.com in title | 0.03 | 0.16 | 0.8451 (71 rows only) |
| formatting | lost apostrophe `Trump s` | 25.82 | 56.06 | 0.6970 |
| formatting | lost apostrophe `don t` | 4.60 | 37.96 | 0.8973 |
| formatting | curly quotes `“ ” ’` | 65.29 | 27.99 | 0.6877 |
| title | ends `- The New York Times` | 17.77 | 0.00 | 1.0000 → real |
| title | ends `- Breitbart` | 6.67 | 0.01 | 0.9991 → real |
| title | ends with any ` - Site` / ` \| Site` | 25.55 | 5.15 | 0.8240 |
| title | 3+ ALL-CAPS words | 0.05 | 25.12 | 0.9982 → fake |
| title | `[VIDEO]`, `(WATCH)`… tag | 0.01 | 24.00 | 0.9996 → fake |
| title | contains `!` | 0.20 | 10.67 | 0.9826 → fake |
| date | mentions 2015 | 12.54 | 7.88 | 0.6005 |
| date | mentions 2016 | 15.07 | 27.34 | 0.6578 |
| date | mentions 2017 | 6.26 | 6.61 | 0.5280 |
| date | mentions 2018 | 4.53 | 0.96 | 0.8166 |
| missing | blank text | 0.00 | 2.11 | 0.9987 → fake |
| missing | missing title | 0.00 | 1.50 | 1.0000 → fake |
| language | not English | 0.01 | 1.52 | 0.9947 → fake |
| length | 1–19 words | 0.45 | 2.44 | 0.8524 |
| length | title > 30 words | 0.00 | 0.51 | 1.0000 → fake |
| duplicate | near-copy of an earlier text | 2.06 | 24.19 | 0.9254 |

**Repeated openings and endings** (top examples): `WASHINGTON (Reuters) -` opens 6,443
real articles and 0 fake ones. `21st Century Wire` opens 734 fake articles.
`via video screen capture` ends 518 fake articles. `BECOME A MEMBER @21WIRE.TV` ends
271. `Key on Twitter @pamkeyNEN` (a Breitbart author sign-off) ends 225 real articles.
`know at briefing@nytimes. com.` ends 157 real articles.

**Title suffixes**: `The New York Times` 6,223 real / 0 fake. `Breitbart` 2,338 real /
2 fake. `America's Finest News Source` (The Onion, satire) 0 / 109. `TruthFeed` 0 / 106.

**Date**: the file has **no date column**, so we can't compare date ranges directly.
The years mentioned in the text differ somewhat by class (2016 is more frequent in fake,
2015 and 2018 in real) but none is close to a pure shortcut.

### C. How far shortcuts alone go

14 patterns qualify as rules (≥ 100 matches, purity ≥ 0.99).

| Rule set | Articles covered | Real covered | Fake covered | Accuracy on covered |
|---|---|---|---|---|
| All 14 rules | 53,668 (**74.40%**) | 85.19% | 64.21% | **0.9995** |
| Without the 3 Reuters patterns (12 rules) | 32,402 (44.92%) | 24.50% | 64.19% | 0.9993 |

In other words, **about three quarters of the dataset can be labelled with 99.95%
accuracy by looking only for source tags, photo credits, title formats and missing
fields**, without reading any content. (24 articles got a tie between rules.)

### D. Labelling is by source

- All 2,338 + 2 titles ending in `- Breitbart` are in the **real** class (2,338 real, 2 fake).
- All 6,223 titles ending in `- The New York Times` are real.
- The Onion's satire (`America's Finest News Source`) is in the **fake** class.

So "real" and "fake" here mean "**came from a site the dataset creators grouped as
reliable / unreliable**". Individual articles were not fact-checked. That's a property
of the dataset that no cleaning can fix, and it will go in the model card.

---

## Proposal: what to remove (WAITING FOR YOUR DECISION)

My recommendation for each item is marked ✅ (do it) or ❌ (don't).
Rows are dropped in step 4 (before splitting) and text is cleaned in step 3, as the
plan says. Nothing has been changed yet.

### Rows to drop or group

| # | Action | Rows affected | Reason |
|---|---|---|---|
| R1 ✅ | Drop rows with **blank/missing text** | 783 (1 real, 782 fake) | No content to learn from. Blankness itself is 99.87% fake. |
| R2 ✅ | **Deduplicate**: keep one text per near-duplicate group (exact duplicates included) | 9,698 copies (723 real, 8,975 fake) | Stops copies across train/test and stops fake stories from counting several times. |
| R3 ✅ | Drop the **7 mixed-label groups** entirely | 20 texts | The same text with both labels: contradictory, so we can't keep one of them fairly. |
| R4 ✅ | Drop **non-English** texts | 566 (3 real, 563 fake) | The pipeline is English. Language is a 99.47%-pure shortcut. |
| R5 ❌ | Drop texts with 1–19 words | 1,064 | My proposal is to **keep** them: they're real (if odd) inputs, and purity is 0.85, not a near-perfect shortcut. Could be revisited after error analysis. |
| R6 ✅ (step 4) | Use near-duplicate groups when splitting | – | Even after dedup, keep each group in one split (a safety net). |

(Counts overlap: e.g. a blank text has no near-dup group. Step 4 will report the exact
final number of rows.)

### Text to strip or normalize (step 3)

| # | Action | Pattern evidence | Reason |
|---|---|---|---|
| T1 ✅ | Remove the **Reuters dateline/tag**: `CITY (Reuters) -` at the start and any `(Reuters)` | 55.96% / 60.71% of real, ~0% of fake | Pure source tag, the single biggest shortcut. |
| T2 ✅ | Remove **photo-credit / media lines**: `Featured image via …`, `via X/Getty Images`, `image via screen capture`, `screengrab`, `screenshot` | 22.63% / 10.90% / 8.85% of fake | Publishing boilerplate of certain fake sites. |
| T3 ✅ | Remove **URLs** (`http…`, `www.`, `bit.ly/…`) and `pic.twitter.com/…` links | 13.03% / 10.79% of fake | Formatting of embedded tweets and links, not content. |
| T4 ✅ | Replace **@handles** with nothing (or a neutral token) | 8.13% real vs 19.56% fake. Author sign-offs like `@pamkeyNEN` | Bylines/sign-offs identify the outlet and author. |
| T5 ✅ | Remove known **site banners and sign-offs**: `21st Century Wire`/`21WIRE` banners, `BECOME A MEMBER…`, `Follow/contact … on Twitter`, `briefing@nytimes.com`-style lines, e-mail addresses | 21WIRE 4.03% of fake, 0% real | Outlet signatures. |
| T6 ✅ | **Normalize quotes and apostrophes**: curly → straight, then turn every apostrophe into a space so `Trump's`, `Trump’s` and `Trump s` all become `trump s` | Lost apostrophes 56.06% of fake vs 25.82% of real. Curly quotes 65.29% of real | These are scraper/storage differences between sources, not writing style. |

### Titles

| # | Action | Evidence | Reason |
|---|---|---|---|
| H1 ✅ | Remove **site-name suffixes** (` - The New York Times`, ` - Breitbart`, ` \| Site`, any ` - Something` up to 40 characters at the end) | NYT suffix 100% real, Breitbart 99.91% real | Explicit source names. |
| H2 ✅ | Remove **media tags** `[VIDEO]`, `(WATCH)`, `[IMAGES]` … | 24.00% of fake, 0.01% of real | Site-specific title convention. |
| H3 ✅ | Model input = **title + text**, with a missing title treated as empty | Missing title is 100% fake, but once titles are concatenated and blanks removed, an empty title leaves no visible marker | Titles carry real signal (headline wording). Step 6 can also compare text-only vs title+text. |
| H4 ❌ | Remove ALL-CAPS words or `!` from titles | ALL-CAPS 25.12% of fake, `!` 10.67% of fake | **Keep.** Sensational style is arguably part of what the task is about. Lowercasing in step 3 removes capitals anyway, but `!` stays. I'll flag it in the model card as a *style* signal. |

### Kept as is (documented, not removed)

- **Mentions of years**: topic/time differences between classes. Removing years would
  destroy content. No date column exists, so a time-based split isn't possible (step 4
  will build a harder split by **source group** instead, e.g. Reuters vs non-Reuters
  real articles).
- **Labels by source** (Breitbart = real, The Onion = fake): can't be fixed by
  cleaning. Documented as a known limitation.

### How we'll check it worked

After step 3, I'll rerun `compute_flags` and `shortcut_coverage` on the **cleaned**
text and report the new coverage, which should be far below 74.40%. Patterns we chose
to keep (e.g. `!`) will still show up. Remember: even then, each class keeps its
sources' overall writing style and topics, so the model will still partly learn
"which kind of site wrote this".

---

## Decisions (this step)

| Choice | Why | Rejected |
|---|---|---|
| Measure with regex patterns + purity/coverage, no model | Transparent, and doesn't touch a future test set to make decisions | Training a probe classifier on all data (it would use test-set information to make decisions) |
| Patterns chosen from frequent openings, endings and suffixes | Data-driven instead of guesswork | A generic list of "fake news words" |
| MinHash, 128 permutations, 5-word shingles, threshold 0.8 | A standard setting for near-duplicate documents, and fast (41 s) | Exact match only (misses edited copies). TF-IDF cosine for all pairs (slow, memory-hungry) |
| Rule threshold: ≥ 100 matches, purity ≥ 0.99 | Only near-perfect, common shortcuts count | Lower purity (would also count real style differences) |

---

## Limits, and what industry uses today

- Regexes only find shortcuts **we thought of**. Unknown ones show up later as top
  model features (step 7). That's the second half of the audit.
- Near-duplicate detection depends on the threshold. Lower thresholds find rewritten
  stories but also false matches.
- **Industry / research practice:** the CLEF CheckThat! lab, FEVER and LIAR datasets
  move the task to *claim-level* fact checking with evidence. Robust evaluation uses
  **source-disjoint splits** (no website in both train and test) and **cross-dataset
  tests** (train on WELFake, test on another dataset). Deduplication with MinHash/LSH
  is standard for training large language models (e.g. text-dedup tools, the
  `datasketch` and `text-dedup` libraries). Tools like **cleanlab** find label errors
  automatically.

---

## Check your understanding

1. `mentions_nytimes` appears in 6.29% of real and 5.04% of fake articles, but
   `title_suffix_nyt` is 17.77% vs 0.00%. Why is only the second a shortcut?
2. Why must deduplication happen **before** the train/test split, not after?
3. After removing every pattern in the proposal, could the model still learn "which
   site wrote this"? Give one way.

<details>
<summary>Answers</summary>

1. Purity. Both classes *talk about* the New York Times about equally often (purity
   0.54), so mentioning it says nothing. The title suffix is how the NYT scraper
   formatted its own articles' titles: it appears only in real articles (purity 1.00),
   so it gives the label away.
2. If you split first, two copies of the same text can land in train and test. The
   model gets them right by memory, and the test score overestimates performance on
   genuinely new articles. Deduplicating after the split can't fix that, because the
   copy is already in both.
3. Yes. Each site has an overall writing style: vocabulary, sentence length, topics it
   covers (Reuters writes about foreign affairs in a neutral tone, many fake sites
   cover US politics with opinionated words). None of that is a single removable
   pattern, and a bag-of-words model will pick it up. That's why we'll also test on a
   source-based split and report the limitation.

</details>

---

## Exercise

Pick one pattern we decided to **keep**, `title_exclamation`. In the notebook:

1. Show 10 random real-class titles that contain `!` (there are only 70: 0.20% of 35,028).
2. Look at them: are they sensational, or are they quotes ("'Lock her up!' chant…")?
3. Write 2–3 sentences: should `!` be treated as a style signal (keep) or a source
   fingerprint (remove)? There's no single right answer. Argue your choice.
