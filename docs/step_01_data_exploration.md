# Step 1: Data inspection (EDA)

## Goal

Get to know the raw dataset before doing anything to it: how big it is, what is missing
or duplicated, what the labels mean, which languages it contains and how long the texts
are. Nothing in `data/raw/` is changed.

> A classifier trained on this data learns patterns of **style, source and topic** in
> this dataset. It does not check facts. This step already shows how strong those
> source patterns are (section "Label meaning" below).

---

## Concepts

### 1. EDA (Exploratory Data Analysis)

**What it is.** Looking at data with simple counts, tables and charts before modelling.

**Why it matters.** Most modelling problems are really data problems: empty texts,
duplicates, a column that gives away the answer. If you find them now, they won't
inflate your scores later without you noticing.

**Tiny example.** `df["label"].value_counts()` takes one line, and it tells you whether
a model that always predicts the same label would already score 90%.

### 2. Corpus and document

**What it is.** In NLP a **corpus** is a collection of texts. Each text (here, one
article) is a **document**.

**Why it matters.** Many NLP statistics (vocabulary size, word frequencies, TF-IDF in
step 6) are computed over the corpus. Others, like length, are computed per document.

### 3. Tokens (first contact)

**What it is.** A **token** is a unit of text the model works with, usually a word.
Here we count "words" crudely by splitting on whitespace:
`"Hello, world!".split()` → `["Hello,", "world!"]`, which is 2 tokens.
The punctuation stays attached to the words. Proper tokenization comes in step 3.

**Why it matters.** Lengths in tokens drive memory use and truncation decisions,
and transformers in step 8 can only read a limited number of tokens.

### 4. Class balance

**What it is.** How many documents each label has.

**Why it matters.** With 95% of one class, accuracy is misleading (always guessing
that class gives 95%). With a near 50/50 split, accuracy is easier to read, but we'll
still report per-class metrics.

### 5. Duplicates and *conflicting* duplicates

**What it is.** An **exact duplicate** is the same text appearing twice. A
**conflicting duplicate** is the same text appearing with *different* labels.

**Why it matters.** If a text is in both the training and the test set, the model is
tested on something it has already memorised, and the score goes up for no real reason.
Conflicting duplicates would mean label noise.

### 6. Language identification

**What it is.** Automatically guessing a text's language. `langdetect` compares the
character n-grams in the text (short letter sequences like `"the"`, `"ing"`, `"ção"`)
with the n-gram profiles of 55 languages.

**Why it matters.** The cleaning (lowercasing vs Arabic normalization), stopword lists
and the choice of pretrained model all depend on the language.

**Tiny example.** `detect("Le chat est sur la table")` → `"fr"`.

### 7. Skewed distributions and log scales

**What it is.** Article lengths range from 0 to 24,234 words. Most articles are a few
hundred words long, with a long tail of very long ones. On a normal axis that tail
squashes everything into one bar. A **log axis** gives each ×10 the same width, so
10, 100 and 1,000 words are evenly spaced.

**Why it matters.** It's the standard way to look at text lengths, word frequencies and
other heavy-tailed quantities. The **median** is more informative than the mean here.

---

## What I did

| File | What it contains |
|------|------------------|
| `src/fake_news/data.py` | `load_raw(cfg)`: reads the CSV and renames the unnamed first column to `row_id`. |
| `src/fake_news/eda.py` | `missing_report`, `label_balance`, `duplicate_report`, `add_length_columns`, `length_stats`, `detect_languages`, `sample_excerpts`, `plot_label_balance`, `plot_length_hist`. |
| `notebooks/01_data_exploration.ipynb` | Runs everything above and shows the outputs (already executed). |
| `tests/test_data.py`, `tests/test_eda.py` | 9 tests on small hand-made DataFrames, where the right answer is known. |
| `data/interim/languages.csv` | Detected language per `row_id` (generated, git-ignored). |
| `reports/metrics/step01_eda.json` | The key numbers below, in machine-readable form. |
| `reports/figures/step01_*.png` | 3 charts. |

**Module change:** I added `eda.py`, which isn't in the target structure. Exploration
helpers aren't loading (`data.py`) or cleaning (`preprocess.py`), and mixing them in
would blur what each module is for.

### Key lines explained

**Blank vs missing** (`missing_report`):

```python
blank = df[col].dropna().astype(str).str.strip().eq("")
```

`NaN` is "no value". `"   "` is a value that contains nothing. pandas only counts
the first as missing, so `.str.strip().eq("")` catches the second kind. It turned out
to matter: **744 blank texts vs only 39 NaN texts**.

**Conflicting duplicates** (`duplicate_report`):

```python
n_labels_per_text = sub.groupby(text_col)[label_col].nunique()
conflicting = n_labels_per_text[n_labels_per_text > 1].index
```

This groups identical texts together and counts how many *different* labels each group
has. More than 1 means the same text appears with both labels.

**Reproducible language detection:**

```python
DetectorFactory.seed = seed
return detect(x[:max_chars])
```

langdetect samples n-grams at random internally, so without a seed it can return
different answers for the same short text on different runs.

**Evidence for the label meaning** (notebook, section 5): for each pattern we build a
True/False column, then `evidence.groupby(df[LABEL]).mean() * 100` gives the % of
each label containing it, because the mean of booleans is the share of `True`.

---

## Results (real numbers from this run)

### Shape and columns
- **72,134 rows**, 4 columns: `row_id` (int), `title` (str), `text` (str), `label` (int).
- `row_id` is exactly 0…72,133 (a saved pandas index, with no information in it).
- Labels: **0 and 1** only.
- **No metadata columns**: no subject, date, source or author.

### Missing / blank

| Column | NaN | Blank (`""`/spaces) |
|--------|-----|---------------------|
| title | 558 (0.77%) | 0 |
| text | 39 (0.05%) | 744 |

- Rows with no usable text: **label 0: 1, label 1: 782**.
- Rows with no usable title: **label 0: 0, label 1: 558**.
- No row is missing both.

So **missingness itself is a label signal**: an empty text or title almost always
means label 1.

### Duplicates (blank/missing texts excluded from text counts)

| Measure | Count |
|---------|-------|
| Rows whose (title, text) pair already appeared | 8,456 |
| Rows whose text already appeared | 8,636 |
| Distinct texts appearing more than once | 7,729 |
| Texts appearing with **both** labels | **0** |

Repeated-text rows per label: **label 0: 407, label 1: 8,229**. Duplicates are therefore
mostly in label 1, and none of them conflict.

### Label balance — `reports/figures/step01_label_balance.png`

| Label | Count | % |
|-------|-------|---|
| 0 | 35,028 | 48.56% |
| 1 | 37,106 | 51.44% |

Nearly balanced.

### Label meaning (evidence, NOT yet confirmed)

| Pattern | % of label 0 | % of label 1 |
|---------|-------------|-------------|
| text contains `(Reuters)` | 60.71 | 0.04 |
| title ends with `- The New York Times` | 17.77 | 0.00 |
| title ends with `- Breitbart` | 6.67 | 0.01 |
| title has 3+ consecutive ALL-CAPS words | 0.05 | 25.12 |

Label 0 mostly looks like mainstream agency and newspaper articles. Label 1 looks like
sensational or blog-style content. **This suggests 0 = real and 1 = fake.** The WELFake
description usually published with the dataset says the opposite (0 = fake, 1 = real).
I have **not** decided this: see the question at the end.

These patterns are also a warning: a model could reach a high score just by spotting
"(Reuters)". Step 2 measures shortcuts like this one.

### Language
`langdetect` on the first 1,000 characters of every text (2 min 4 s):

| Language | Label 0 | Label 1 | Total |
|----------|---------|---------|-------|
| en | 35,024 | 35,674 | 70,698 |
| unknown (blank/undetectable) | 1 | 869 | 870 |
| ru | 0 | 156 | 156 |
| es | 0 | 150 | 150 |
| de | 0 | 112 | 112 |
| fr | 1 | 45 | 46 |
| ar | 0 | 19 | 19 |
| other (sw, pt, tr, it, …) | small counts | | |

- **98.01%** English overall, **99.08%** among non-blank texts.
- Non-English texts are almost all label 1. That's another shortcut: "text is in
  Russian" → label 1.
- Some label-0 "non-English" hits are really very short texts (e.g. `"No."`,
  `"advertisement"`) that langdetect guesses wrong.

**Conclusion: the dataset is English.** We'll use English preprocessing (lowercasing,
not Arabic normalization).

### Text lengths — `reports/figures/step01_text_words_hist.png`, `reports/figures/step01_title_words_hist.png`

| | Label 0 | Label 1 |
|---|---|---|
| Text words: median | 427 | 369 |
| Text words: mean | 577.6 | 505.6 |
| Text words: 25% / 75% | 241 / 783 | 217 / 568 |
| Text words: max | 14,641 | 24,234 |
| Title words: median | 11 | 13 |
| Title words: max | 30 | 72 |
| Title chars: mean | 68.8 | 83.9 |
| Texts under 20 words | 158 | 1,689 |

- Label-0 titles are short and consistent (max 30 words). Label-1 titles are longer
  and vary more.
- The label-0 text histogram has a **second bump around ~100 words**. That's worth
  checking in step 2, since it may be one source's article format (short wire briefs).
- Very short texts are mostly label 1.

### Examples (5 per label, first 150 characters, sampled with seed 42)

Label 0: *"Two People Die after Eating Raw-Milk Cheese Made in New York State - The New York Times"*;
*"BELFAST (Reuters) - A senior member of Northern Ireland s Democratic Unionist Party…"*;
*"BRASILIA (Reuters) - Three senior Brazilian law enforcement officials…"*;
*"WASHINGTON (Reuters) - U.S. Director of National Intelligence James Clapper…"*;
*"BUENOS AIRES (Reuters) - Argentine President Mauricio Macri s business-friendly coalition…"*

Label 1: *"Why Trump Won; Why Clinton Lost"* / *"WashingtonsBlog By Robert Parry…"*;
*"THE JACK BLOOD SHOW: 'From May Day Riots to Globalism' with 21WIRE guest…"*;
*"Social Media Rips Republicans A New One For All-White Selfie Touting 'Unity'"*;
*"What's Happening In Oregon Is TREASON, Our Founders Explicitly Wrote AGAINST Insurrection"*;
*"Right Wing Fear Profiteers Warn Of Coming 'Civil War' Over Scalia's 'Murder'"*

Notice `"Macri s"` and `"Ireland s"`: the apostrophe has been lost in some texts.
That's a formatting fingerprint that differs by source (another thing for step 2).

---

## Decisions

| Choice | Why | Rejected |
|--------|-----|----------|
| Rename `Unnamed: 0` → `row_id` and keep it | Stable ID to trace any row back to the raw file, and to save split indices in step 4 | Dropping it (we'd lose traceability). Using it as a feature (it's just a row number) |
| Count blank strings separately from NaN | 744 blanks vs 39 NaN: ignoring blanks would hide most empty texts | Only `isna()` |
| Exclude blank texts from duplicate counts | Hundreds of `""` would otherwise count as one giant duplicate group | Counting them |
| langdetect on the first 1,000 characters | Accurate enough for language ID, and about 1.8 ms per text | Whole text (slower, no benefit). A heuristic like the share of ASCII letters (less reliable) |
| Log x-axis for text length | 0–24,234 words with a long tail | Linear axis (unreadable) |
| Neutral names "label 0 / label 1" | The meaning isn't confirmed yet | Assuming the published description |
| Don't drop anything yet | This is inspection only. Removing data is decided after step 2 | Cleaning now |

---

## Limits, and what industry uses today

- **Whitespace word counts are approximate.** Real tokenizers split punctuation,
  contractions, URLs and so on (step 3).
- **langdetect is old and unreliable on short texts.** Industry uses **fastText
  `lid.176`** or Google's **CLD3**, which are faster and more accurate, and for
  multilingual pipelines, model-based identifiers.
- **Exact duplicates are only the start.** Near-duplicates (the same article with a
  different headline or footer) are found with **MinHash / LSH** (`datasketch`) or
  embedding similarity, which we'll try in step 2.
- **EDA tools:** `ydata-profiling` or Sweetviz produce automatic reports, and for text
  data, teams often look at random samples in labelling tools such as Argilla or
  Label Studio.
- **Data documentation:** industry teams write a *datasheet* for each dataset
  (Gebru et al., "Datasheets for Datasets") that records its source, label definitions
  and known biases. The label question below is exactly why.

---

## Check your understanding

1. Why does `missing_report` report 39 missing texts, while the notebook says 783 rows
   have no usable text?
2. All duplicated texts have the same label (0 conflicting). Why are duplicates still a
   problem for evaluation?
3. Only ~1% of non-blank texts are non-English, and almost all of them are label 1.
   Why could that be a problem, even though it's a small share?

<details>
<summary>Answers</summary>

1. pandas counts only `NaN` as missing. 744 more texts are empty or whitespace-only
   strings: not NaN, but with no content. 39 + 744 = 783.
2. If a copy of a text lands in training and another in test, the model only has to
   remember it, not generalise, so the test score is inflated. Duplicates also give
   some articles more weight in training. That's why we deduplicate **before**
   splitting (step 4).
3. The model can learn "non-English → label 1", a rule about language, not about
   misinformation. It gets those examples right for the wrong reason, and on new data
   (e.g. real Russian news) it would be wrong. It's one of the shortcuts we'll audit
   in step 2.

</details>

---

## Exercise

In the notebook, find the **20 most frequent first words of the text** for each label
(hint: `df[TEXT].fillna("").str.split().str[0]`, then `value_counts()` per label).
Do you see any source names or datelines? Write down what you find: we'll compare it
with the leakage audit in step 2.
