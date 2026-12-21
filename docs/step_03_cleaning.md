# Step 3: Cleaning & preprocessing

## Goal

Turn raw articles into model input in two stages:

1. **De-leaking**: remove the source fingerprints you approved in step 2 (T1–T6, H1–H3).
2. **Normalization**: standard NLP clean-up (case, punctuation, numbers, optional
   stopwords/lemmas).

Then **check** that the shortcuts are really gone, by re-running the step-2 audit on the
cleaned text, and save the result to `data/processed/`. No rows are dropped here: that
happens in step 4, before the split.

> Even after cleaning, a classifier learns patterns of style, source and topic in *this*
> dataset. It does not check facts.

---

## Concepts

### 1. Text normalization

**What it is.** Making text that *means* the same thing *look* the same:
`Trump`, `TRUMP` and `trump` become one token, `“quoted”` becomes `"quoted"`.

**Why it matters.** A bag-of-words model treats every distinct string as a separate
feature. Without normalization, the same word is split across several features, each
with fewer examples to learn from.

**Tiny example.** `"Wow!! It's 2016"` → `wow ! ! it s 2016`.

### 2. Tokens and vocabulary

A **token** is one unit the model sees (here a word, or `!`/`?`). The **vocabulary** is
the set of distinct tokens in the corpus. With TF-IDF in step 5, vocabulary size ≈ number
of features, so it drives memory, speed and how sparse the data is.

### 3. Lowercasing

**What it is.** Converting everything to lower case.

**Trade-off.** It merges `Apple` (company) with `apple` (fruit) and throws away
SHOUTING. Here it is also useful for de-leaking: ALL-CAPS titles are 99.7% fake
(step 2, H4). We decided to *keep* that style signal, and lowercasing removes it from the
model input anyway. `!` stays.

### 4. Stopwords

**What it is.** Very frequent function words (`the`, `and`, `of`, `is`). Removing them
was standard in older pipelines.

**Why we don't (by default).** TF-IDF already gives words that appear in every document a
low weight. Stopwords also carry style (`I`, `you`, `we`, `not` are stopwords in
scikit-learn's list), and style is part of what separates the classes. It's a flag
(`remove_stopwords`), to test in step 6.

### 5. Stemming vs lemmatization

- **Stemming** chops endings by rule: `studies` → `studi`, `running` → `run`. Fast, crude.
- **Lemmatization** looks words up in a dictionary (WordNet): `geese` → `goose`,
  `was` → `be`. Better quality but slower, and without part-of-speech tags it makes
  mistakes (WordNet assumes "noun" and turns `was` into `wa`).

Our `_lemma` tries the verb form first and skips short words and stopwords, which avoids
the worst errors. Default: **off** (see Results).

### 6. Why de-leaking comes before normalization

The step-2 regexes look for `(Reuters)`, `[VIDEO]`, `Getty Images`... **with their
original case and punctuation**. If we lowercased and stripped punctuation first, the
patterns would be harder to find, and we couldn't re-audit with the same tools. So:

```
raw ──remove_leakage / clean_title──▶ *_deleaked (case kept) ──normalize──▶ *_clean (model input)
```

### 7. Regular expressions, and how they fail

A regex removes exactly what it describes, and two things go wrong in practice:

- **too greedy**: it eats real content. `featured image` would also delete
  "Sabo has previously *featured images* of Trump".
- **cut in the middle**: it stops partway through a fingerprint and leaves a piece that is
  *still* a fingerprint. We hit this twice (see Results, part E).

That's why every pattern has a test, and why we re-audit afterwards.

---

## What I did

| File | What it contains |
|------|------------------|
| `src/fake_news/preprocess.py` | **Layer 1**: `strip_html`, `normalize_quotes`, `remove_reuters_tags`, `remove_photo_credits`, `remove_urls_emails_handles`, `remove_signoffs`, `tidy_whitespace`, `remove_leakage` (body), `clean_title`. **Layer 2**: `PreprocessOptions` (flags), `normalize`, `tokenize`, lemmatizer helpers. **Pipeline**: `preprocess_text`, `preprocess_frame`, `vocabulary`. |
| `tests/test_preprocess.py` | 40 tests: one or more per pattern, "doesn't eat content" checks, each normalization flag, the frame columns. |
| `src/fake_news/eda.py`, `tests/test_eda.py` | Added `plot_bar` (+1 test). |
| `notebooks/03_cleaning.ipynb` | Runs the pipeline, before/after examples, re-audit, vocabulary study, save (executed). |
| `configs/config.yaml` | New `preprocess:` section with the chosen flags. |
| `requirements.txt` | Added `nltk==3.10.4` (lemmatizer) and `pyarrow==26.0.1` (Parquet). |
| `data/processed/clean.parquet` | All 72,134 rows: `row_id`, `label`, `title_clean`, `text_clean`, `content_clean` + step-4 helper columns `blank_text`, `lang`, `near_dup_group` (git-ignored). |
| `data/interim/deleaked.parquet` | `title_deleaked`, `text_deleaked` (case kept) per `row_id`, for audits and for the transformer in step 8, which prefers cased text. |
| `reports/metrics/step03_cleaning.json` | All numbers below. |
| `reports/figures/step03_patterns_after_cleaning.png`, `step03_vocabulary_size.png` | Charts. |

**Environment note:** the project `.venv` had never finished installing (no pip, empty
`site-packages`), so I rebuilt it with `uv venv --python 3.14 .venv` and
`uv pip install -r requirements.txt -e .`. All 66 tests pass in it.

### Key lines explained

**Order of de-leaking** (`remove_leakage`):

```python
text = strip_html(text)            # &amp; and <b> can hide other patterns
text = normalize_quotes(text)      # regexes below expect straight quotes
text = remove_reuters_tags(text)   # T1
text = remove_photo_credits(text)  # T2
text = _EMAIL.sub(" ", text)       # e-mails BEFORE sign-offs (bug fix, see E)
text = remove_signoffs(text)       # T5: banners contain handles/site names...
text = remove_urls_emails_handles(text)  # ...so URLs and @handles go after (T3, T4)
```

**Apostrophes** (T6):

```python
_APOSTROPHE = re.compile(r"(?<=\w)'(?=\w)")
```

`(?<=\w)` and `(?=\w)` are *lookarounds*: "a letter before and after", without
consuming them. So `Trump's` → `Trump s` and `don't` → `don t`. That's the same form
the fake-class scraper produced (`Trump s`), so how the source stored apostrophes no
longer tells the classes apart.

**Title suffix** (H1):

```python
_TITLE_SUFFIX = re.compile(r"\s[-|\u2013\u2014]\s[^-|\u2013\u2014]{2,40}$")
```

A space, a dash/pipe/en-dash/em-dash, a space, then 2–40 characters with no other dash
up to the end of the string (`$`). It catches ` - The New York Times`, ` | twitchy.com`.

**Guarded patterns** (performance): a pattern like `[^.\n]{0,150}is available from Regnery`
starts with an open-ended span, so the regex engine tries it at *every character* of
every article. Running it only when `"Regnery" in text` skips almost all articles (a plain substring check is very fast):

```python
for keyword, pattern in _GUARDED_SIGNOFFS:
    if keyword in text:
        text = pattern.sub(" ", text)
```

**Normalization with `!` and `?` kept** (`punctuation="keep_excl_q"`):

```python
text = _EXCL_Q.sub(r" \1 ", _NON_WORD_EXCEPT_EQ.sub(" ", text))
```

First every character that is not a letter, digit, space, `!` or `?` becomes a space,
then `!`/`?` get spaces around them so they become separate tokens: `wow!!` → `wow ! !`.

**Fair re-audit**: we run the *same* `lk.compute_flags` on `title_deleaked`/`text_deleaked`,
and only on the rows step 4 will keep (blank, non-English, near-duplicate copies and
mixed-label groups excluded), so "before" and "after" are measured on the same 61,108
articles.

---

## Results (real numbers from this run)

### A. Before / after (excerpts from the notebook)

| | Raw | Clean (model input) |
|---|---|---|
| Real, Reuters | `BRUSSELS (Reuters) - British Prime Minister Theresa May s offer…` | `may brexit offer would hurt cost eu citizens british prime minister theresa may s offer…` |
| Real, NYT title | `Supreme Court Won’t Hear Appeal From Texas on Voter ID Case - The New York Times` | `supreme court won t hear appeal from texas on voter id case …` |
| Fake, title tag | `… Claims Trump Isn’t Responsible For Hiring Flynn (VIDEO)` | `… claims trump isn t responsible for hiring flynn …` |
| Fake, ending | `…likely committed crimes.Watch this all happen below:Featured image via screengrab` | `…likely committed crimes watch this all happen below` |
| Fake, 21WIRE | `21st Century Wire says Amid the tossing and turning…` | `… amid the tossing and turning …` |

**Characters removed by de-leaking** (title + text, per article):

| Class | Mean | Median | 75th pct | Max |
|---|---|---|---|---|
| real | 1.92% | 1.19% | 2.24% | 49.58% |
| fake | 2.75% | 1.23% | 3.06% | 100.00% |

So de-leaking is light: a typical article loses about 1% of its characters. The 100%
cases are fake-class articles that were *only* boilerplate (e.g. a bare photo credit).

### B. Re-audit: shortcut patterns before → after (61,108 rows kept for modelling)

`reports/figures/step03_patterns_after_cleaning.png`

| Pattern | % real before → after | % fake before → after | Purity after |
|---|---|---|---|
| `(Reuters)` tag | 60.46 → **0.00** | 0.05 → 0.00 | – |
| text starts `CITY (Reuters) -` | 55.76 → **0.00** | 0.00 → 0.00 | – |
| title ends `- The New York Times` | 18.14 → **0.00** | 0.00 → 0.00 | – |
| title ends `- Breitbart` | 6.81 → **0.00** | 0.00 → 0.00 | – |
| "Featured image" | 0.00 → 0.00 | 31.09 → **0.00** | – |
| "Getty Images" | 0.02 → 0.00 | 14.97 → **0.00** | – |
| `pic.twitter.com` | 0.02 → 0.00 | 11.44 → **0.00** | – |
| URL in text | 0.69 → 0.04 | 13.13 → **0.01** | 0.86 |
| `@handle` | 8.27 → 0.00 | 20.69 → **0.01** | 0.67 |
| `[VIDEO]`-style title tag | 0.01 → 0.00 | 24.39 → **0.00** | – |
| curly quotes | 65.98 → **0.00** | 27.71 → 0.00 | – |
| "21st Century Wire" | 0.00 → 0.00 | 2.79 → **0.00** | – |
| "Reuters" anywhere | 61.54 → 14.20 | 1.64 → 1.54 | 0.92 |
| title 3+ ALL-CAPS words *(kept, H4)* | 0.05 → 0.05 | 20.34 → 20.22 | 0.997 |
| title contains `!` *(kept, H4)* | 0.20 → 0.19 | 8.86 → 8.77 | 0.973 |
| mentions 2016 *(kept)* | 15.09 → 15.09 | 26.78 → 26.78 | 0.58 |

**Shortcut coverage** (rules = ≥ 100 matches and purity ≥ 0.99, as in step 2):

| | Rules | Articles covered | Accuracy on covered |
|---|---|---|---|
| Before cleaning | 10 | 46,183 (**75.58%**) | 0.9994 |
| After cleaning | 1 (`title_allcaps_3`) | 5,438 (**8.90%**) | 0.9969 |

(Before = 75.58% rather than step 2's 74.40% because this is measured on the 61,108 rows
kept for modelling, not on all 72,134.)

The only rule left is ALL-CAPS titles, which we chose to keep (H4). This audit is run
on *case-kept* text, but the **model input is lowercased**, so a model never sees the
capitals. `!` stays visible to the model, on purpose.

**Why "Reuters" is still in 14.20% of real articles.** What's left is content, not tags:
"told Reuters", "seen by Reuters", "a Reuters/Ipsos poll". That's how Reuters writes about
its own reporting. It is a house-style signal (purity 0.92), not inserted boilerplate,
and removing the word would also delete real content in fake-class articles that cite
Reuters (1.54%). It's on the list for step 7: if `reuters` is a top feature, we'll know.

### C. Unknown fingerprints: what the second audit found

The regexes only find shortcuts we already knew about. So, as in step 2, I listed the
most frequent first/last 4 words of the **cleaned** text per class. The first pass
showed a new layer of single-class boilerplate, which I added as patterns. All are in the
same categories you approved (T1 Reuters tags, T5 sign-offs, H1 title suffixes):

| Found after the first cleaning pass | Class | Rows (whole file) |
|---|---|---|
| `This article was funded in part by SAP. It was independently created by the Reuters editorial staff…` | real | 180 |
| `SAP is the sponsor of this coverage…` | real | 84 |
| `(Reporting by …; Editing by …)` credit lines | real | 309 (+8 fake) |
| `(Want to get this briefing by email?…)`, `What did you like?… Let us know at` (NYT) | real | 157 / 158 |
| Breitbart bios: `Reach him directly at`, `…is available from Regnery`, `founding member of the Breitbart Texas team` | real | 105 / 106 / 95 |
| `… contributed to this report.` | real | 304 (+5 fake) |
| `The post … appeared first on We Are Change / Shadowproof` | fake | 223 |
| `READ MORE … NEWS AT: 21st Century Wire … Files` | fake | 852 |
| `SUPPORT OUR WORK BY SUBSCRIBING & BECOMING A MEMBER` | fake | 267 |
| `Tune in to the Alternate Current Radio Network (ACR)` | fake | 257 |
| `Please LIKE and SHARE this story…`, `Read more: Daily Mail` | fake | 98 / 120 |
| `Featured images via` (plural, missed by T2) | fake | (part of 8,398) |
| `… - The Onion` (The Onion titles have **two** suffixes) | fake | 111 |

Each was checked on the full file: they match only boilerplate, in one class.

**What is still there** (second pass, top endings after cleaning):

| Ending (4 words) | Real | Fake |
|---|---|---|
| `said in a statement` | 245 | 1 |
| `contributor for breitbart texas` | 130 | 1 |
| `last night s briefing` (NYT) | 118 | 0 |
| `for armed american radio` (Breitbart bio) | 105 | 0 |
| `! ! donate !` | 0 | 67 |
| `read more daily caller` | 0 | 64 |

and openings like `u s president donald` (789 real, 0 fake): that's Reuters' style
for "U.S. President Donald Trump", not a tag.

I **stopped here** on purpose. Each remaining item covers ≤ 0.2% of rows, every pass
finds a smaller tail, and some are genuine style (`said in a statement`). Chasing them
one by one has diminishing returns. The remaining safety nets are the source-based split
(step 4) and inspecting the model's top features (step 7).

### D. Vocabulary size at each stage (61,108 rows kept)

`reports/figures/step03_vocabulary_size.png`

| Stage | Distinct tokens | Change |
|---|---|---|
| raw (case-sensitive) | 242,478 | |
| de-leaked | 220,376 | −9.1% |
| + lowercase, punctuation handled (**saved**) | 173,863 | −21.1% |
| + stopwords removed | 173,547 | −316 tokens |
| + lemmatized | 149,812 | −13.7% |

Median tokens per article: real 445 → 257 without stopwords, fake 397 → 212.

- **Stopwords**: removing them barely changes the vocabulary (there are only ~318 of
  them), but it **halves the length of every article**. That's why they're usually
  removed for speed, and why TF-IDF can handle them instead.
- **Lemmatization** cuts the vocabulary by 13.7%:
  `the senators were running for re election and their campaigns have raised millions`
  → `senator run election campaign raise million`. It loses tense and number (`raised` vs
  `raise`), which can carry style. Kept **off** by default and left as a flag to compare
  in step 6.
- **De-leaking alone** removed 22,102 distinct tokens: URLs, handles, e-mail fragments,
  credit names. Many of those were perfect single-source identifiers.

### E. Two bugs found by the re-audit (fixed)

1. `You can follow him on Twitter @tciccotta or email him at tciccotta@breitbart. com`
   became `You can eitbart. com`. The "Follow … on Twitter" regex took 40 characters after
   "Twitter" and stopped in the middle of the e-mail, so the e-mail regex no longer
   matched. **Fix:** remove e-mails first.
2. `…or like his page at Facebook.` became `…ook`: the same 40-character limit, in the
   middle of a word. **Fix:** the pattern now takes the rest of the sentence (up to `.` or
   the end of the text) or, if that's too far, only the `@handle`.

Both now have tests. A half-removed fingerprint is still a fingerprint (`eitbart com`
appeared in 134 real articles and 0 fake ones).

3. **Found later, in step 5** (the baseline's top features): `pic twitter` was a top "real"
   feature. The real-class scrapers (NYT, Breitbart) stored every domain **with a space**:
   `nytimes. com`, `breitbart. com`, `pic. twitter. com/…`. That's 1,194 real articles vs
   12 fake ones, and T3's URL pattern only matched the unspaced form. **Fix:** a
   `_SPACED_DOMAIN` pattern (lowercase TLD only, so "the internet. Net neutrality" is
   safe). Steps 3–5 were re-run; the step-4 splits did not change. The numbers in this
   doc are from the re-run.

### F. Side effects

- **Duplicates created by cleaning**: 1 new exact duplicate of `content_clean` among
  kept rows (fake class). Two texts that differed only by boilerplate are now identical.
  Step 4 deduplicates on `content_clean` as well.
- **Empty after cleaning**: 6 kept rows (all fake) have an empty `content_clean`. They
  were entirely boilerplate. Step 4 drops them with the blank texts.

---

## Decisions (this step)

| Choice | Why | Rejected |
|---|---|---|
| Two layers, de-leaking kept case-sensitive | It can be re-audited with the step-2 regexes; the transformer (step 8) can use cased text | One combined function (couldn't verify the de-leaking separately) |
| Lowercase: on | Merges spelling variants; also hides ALL-CAPS (99.7% fake) | Keeping case (bigger vocabulary, more source style) |
| Numbers: keep | Years and figures are content; `numbers="token"` is a flag for step 6 | Replacing all digits by `0` by default |
| Punctuation: removed except `!` and `?` as tokens | H4: emphatic punctuation is a style signal we chose to keep | Keeping everything (`said.` ≠ `said`) or removing everything |
| Stopwords: kept | TF-IDF down-weights them; pronouns/negations carry style | Removing by default |
| Lemmatization: off (flag) | −13.7% vocabulary, but loses tense/number and needs an extra dependency | On by default |
| Extra boilerplate patterns from the re-audit | Same categories as the approved T1/T5/H1 rules, each single-class | Leaving known fingerprints because they weren't in the first list |
| Stop at ≤ 0.2%-coverage leftovers | Diminishing returns; covered by steps 4 and 7 | Endless pattern-chasing |
| Save all rows + helper columns; drop rows in step 4 | Step 3 is about text and step 4 about rows; every choice stays traceable | Dropping rows here |

---

## Limits, and what industry uses today

- **Regex de-leaking only removes what we can name.** Writing style, topic choice and
  vocabulary still differ by source. This dataset will still be easier than real life.
- **Patterns are tuned to this dataset**: they wouldn't transfer to articles from other
  sites. That's fine here because the goal is to remove *this* dataset's shortcuts.
- **Language**: the pipeline is English-only (non-English rows are dropped in step 4).
- **Industry practice:**
  - Transformer models (step 8) use their own *subword tokenizers* (BPE/WordPiece) on
    cased, punctuated text, so lowercasing, stopword removal and lemmatization are
    usually **not** applied for them. That's why `deleaked.parquet` is saved.
  - spaCy offers tokenization and lemmatization with part-of-speech tags (more accurate
    than WordNet without tags).
  - Boilerplate removal tools for web text: `trafilatura`, `jusText`, `boilerpy3`. They
    work on HTML pages, which we don't have.
  - Large-scale dataset cleaning (e.g. for LLM pre-training) combines heuristic filters,
    MinHash dedup (step 2) and *classifier-based* quality filters.

---

## Check your understanding

1. Why do we re-audit the **de-leaked** text (case kept) and not `content_clean`?
2. Removing stopwords barely changes the vocabulary size (−316 tokens). Why does it
   still halve the number of tokens per article?
3. The `title_allcaps_3` rule survives the re-audit with purity 0.997. Is that a problem
   for the model?
4. Why is a regex that stops in the middle of `tciccotta@breitbart. com` worse than one
   that doesn't match at all?

<details>
<summary>Answers</summary>

1. The step-2 patterns look for `(Reuters)`, `[VIDEO]`, `Getty Images` with their case and
   punctuation. On `content_clean` most of them couldn't match anyway (no brackets, no
   capitals), so the check would always look perfect, even if traces were left as plain
   words. Checking the de-leaked text uses the same "ruler" as step 2.
2. Vocabulary counts **distinct** tokens: there are only ~318 stopwords. Token count is
   about **frequency**: `the`, `of`, `and` are the most frequent words in English, so
   they make up about 40% of running text.
3. No for the bag-of-words model: the model input is lowercased, so it can't see
   capitals. It matters for a cased transformer (step 8) and for any feature that counts
   capital letters. We kept this style signal on purpose (H4) and will name it in the
   model card.
4. A non-matching regex leaves the full e-mail, which other rules can still catch. A
   half-match leaves a *new*, unknown fragment (`eitbart com`) that no rule targets but
   that still identifies the source perfectly (134 real, 0 fake).

</details>

---

## Exercise

In the notebook, pick 5 random **fake** rows with `content_clean` containing `!` and 5
random **real** rows containing `?`. Print them, then:

1. Are the `!`/`?` mostly in quotes ("Lock her up!") or in the author's own voice?
2. Re-run `preprocess_frame` with `PreprocessOptions(punctuation="remove")` and compare
   the vocabulary size. How many tokens does keeping `!`/`?` add? (Hint: exactly 2 types,
   but how many *occurrences*?)
3. In 2–3 sentences: does this change your view on H4?
