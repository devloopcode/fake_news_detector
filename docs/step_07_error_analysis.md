# Step 7: Error analysis and feature inspection

## Goal

Understand **what** the chosen model (step 6: linear SVM, word 1-2-grams, lemmatized text,
alpha 0.1) relies on, and **where** it fails. Still on validation data only.

1. Read the top features and sort them into groups.
2. **Ablation**: remove one group of features at a time, refit, and measure the drop.
3. Look at errors by source group and by length, and at the most confident mistakes,
   explained feature by feature.

This is the second half of the leakage audit: step 2 searched for shortcuts we could
name in advance, and this step reads the model to find the ones we couldn't.

> A fake news classifier learns patterns of style, source and topic in *this* dataset.
> It does not check facts.

---

## Concepts

### 1. Reading a linear model

For a linear model, an article's score is

```
score = bias + Σ (weight of feature × value of the feature in this article)
```

so each feature's **contribution** to one article is just `weight × value`. Large positive
contributions push towards "fake", large negative ones towards "real". This is exact, not an
approximation: the contributions plus the bias add up to the score (a unit test checks it).

### 2. Ablation

Remove a group of features, retrain, and compare. If the score barely moves, the model
didn't need that group, or it found **the same information elsewhere** (redundancy). If it
drops a lot, the model depended on it. Ablation answers "how much does the model need X?",
which reading weights alone can't: a large weight on a rare feature may matter less than
small weights on common ones.

### 3. Error analysis by slice

A single score hides where the model fails. Splitting errors by **slice** (source group,
length, class) shows whether mistakes are spread evenly or concentrated. Concentrated
errors usually point to a data property, not a model bug.

### 4. Label noise vs model error

When the model is confidently wrong, there are three possibilities: the model is wrong, the
**label** is wrong (or debatable), or the article is genuinely ambiguous. With
**source-based labels** (step 2), a Reuters story re-posted on a "fake" site carries the
"fake" label, and the model can't be expected to get it "right".

---

## What I did

| File | What it contains |
|------|------------------|
| `src/fake_news/analysis.py` | `FEATURE_GROUPS` (4 groups of tokens/phrases), `feature_names`, `top_features`, `ngram_mask`, `group_mask`, `explain` (per-article contributions), `error_rates`, `confident_errors`. |
| `tests/test_analysis.py` | 5 tests: weight signs, whole-token matching (`say` ≠ `essay`, `0 0` ≠ `10 0`), group membership, contributions add up to the score, error tables. |
| `notebooks/07_error_analysis.ipynb` | Fit, top features, ablation, error slices, confident errors (executed). |
| `reports/metrics/step07_error_analysis.json` | All numbers below. |
| `reports/figures/step07_ablation.png`, `step07_errors_by_source.png` | Charts. |

### Key lines explained

**Whole-token matching** (`ngram_mask`): an n-gram is split into tokens, and phrases are
matched with spaces around them:

```python
parts = name.split(" ")
padded = f" {name} "
tok.intersection(parts) or any(f" {p} " in padded for p in phrases)
```

so the token `say` matches `he say` but not `essay`, and the phrase `0 0` matches `0 0 0` but
not `10 0`.

**Ablation without re-vectorizing**: the TF-IDF matrix is built once per setting; removing a
group = dropping its columns (`Xa[:, keep]`) and refitting only the classifier. Each refit takes
a few seconds; the whole ablation, about 100 s.

**Per-article explanation** (`explain`):

```python
x = pipe[:-1].transform([text])                  # the article's TF-IDF values (sparse)
contrib = x.data * pipe[-1].coef_[0][x.indices]  # weight × value, only for features present
```

---

## Results (real numbers from this run, validation)

The chosen model on random validation: macro-F1 **0.9586**, accuracy 0.9592, ROC-AUC 0.9923
(same as step 6).

### A. Top features, sorted into groups

| → real | weight | group | → fake | weight | group |
|---|---|---|---|---|---|
| president donald | −6.97 | | via | 11.59 | source traces |
| say | −6.96 | wire style | read more | 6.56 | source traces |
| http | −5.17 | source traces | ! | 6.10 | web style |
| say on | −4.58 | wire style | october | 4.53 | topic and time |
| for breitbart | −3.81 | source traces | 2016 | 3.83 | topic and time |
| breitbart | −3.24 | source traces | the us | 3.72 | |
| thursday | −3.19 | wire style | 0 | 3.68 | |
| 2017 | −3.16 | topic and time | via breitbart | 3.53 | source traces |
| on tuesday / monday / friday … | ≈ −2.8 | wire style | watch, just, ? , this, t, below | ≈ 2.7–3.3 | web style |
| milo | −2.66 | topic and time | hillary, november, obama, trump | ≈ 2.1–3.2 | topic and time |
| more here | −2.56 | source traces | source, for entire, entire story, snip, wfb, nyp, rt, 0 0 | ≈ 1.9–3.1 | source traces |
| mr, ms, percent, add, u s | ≈ −2.0 to −2.4 | wire style | | | |
| tell reuters, reuters | ≈ −2.0 to −2.3 | source traces | | | |

Among the 300 largest weights: 29 source traces, 35 wire style (all → real), 19 web style
(17 → fake), 26 topic and time, and 191 "other" (ordinary topical words).

**New leftover traces.** The strongest "fake" feature, `via`, and many others come from
**attribution lines** of re-posting sites: `Read more: WFB`, `Source: Zero Hedge`,
`Via LiveLeak`, `For entire story: Infowars`, `{snip}`, share counters (`0 0 0 0`). They
appear in 1,475 (`read more`), 745 (`Source:`) and 235 (`for entire story`) fake articles in
the kept data. On the real side, `http` comes from links stored as `https: .` (293 real vs 7
fake) and `more here`/`more from` from "Click for more from The Wall Street Journal". These
are boilerplate in the sense of step 2, but **some are also content** ("via FOX News",
"a source said"), so they can't be removed as cleanly as a dateline.

### B. Ablation (`reports/figures/step07_ablation.png`)

| Removed | n-grams removed | macro-F1 R | Δ R | ROC-AUC X | Δ X | macro-F1 X |
|---|---|---|---|---|---|---|
| nothing | 0 | 0.9586 | – | 0.8503 | – | 0.5049 |
| source traces | 2,192 | 0.9542 | −0.44 pts | 0.8416 | −0.87 pts | 0.4960 |
| wire style | 15,937 | 0.9577 | −0.09 pts | 0.8305 | −1.97 pts | 0.5143 |
| web style | 15,463 | 0.9554 | −0.32 pts | 0.8230 | **−2.72 pts** | 0.4978 |
| topic and time | 11,948 | 0.9566 | −0.20 pts | 0.8432 | −0.70 pts | 0.4980 |
| **all four groups** | 45,135 (5%) | 0.9464 | **−1.22 pts** | 0.7732 | **−7.70 pts** | 0.4981 |

What it shows:

1. **In-distribution, the model barely needs any single group.** Removing all four costs only
   1.2 points. The information is **redundant**: an outlet's identity is spread across
   thousands of ordinary words (topics it covers, names it uses, how it phrases things). Remove
   the obvious markers and the model finds the same outlet another way.
2. **The leftover source traces are worth about 0.4 points** in-distribution and 0.9 points of
   cross-source AUC. Removing them in cleaning would make the evaluation slightly more honest,
   but wouldn't change any conclusion.
3. **Across sources, style is what transfers**: web style (`!`, `?`, `watch`, `just`) and wire
   style (`say`, weekdays, `Mr.`) are the groups whose removal hurts cross-source ranking most.
   Topic and time matter little across sources.
4. **Cross-source macro-F1 stays ≈ 0.50 whatever we remove**: the threshold problem from
   step 6 isn't caused by any one group.

### C. Where the errors are (`reports/figures/step07_errors_by_source.png`)

| Source group | Class | Rows | Error rate |
|---|---|---|---|
| reuters | real | 3,118 | **0.4%** |
| nyt | real | 948 | 0.9% |
| featured_image | fake | 1,402 | 1.4% |
| title_tag | fake | 505 | 3.0% |
| 21wire | fake | 101 | 5.9% |
| other | fake | 2,005 | 6.2% |
| other | real | 725 | **14.9%** |
| breitbart | real | 354 | **21.5%** |

By length: 2.2% errors under 100 words, 3.9–4.7% for longer articles (no strong trend).

- The model is **almost perfect on outlets with a strong house style** (Reuters, NYT,
  Featured-image sites) and much weaker elsewhere.
- **Breitbart (labelled real) has a 21.5% error rate.** It writes in an opinionated,
  web-native style (`watch`, `!`, partisan vocabulary) that the model associates with the fake
  class. Its "real" label comes from how the dataset creators grouped the site, not from the
  writing. This is the source-based labelling problem from step 2 seen from the model's side.
- "Other" real articles (no recognizable fingerprint) are wrong 14.9% of the time.

### D. The most confident mistakes

**Real articles scored most "fake":**

| Score | Source group | Title |
|---|---|---|
| +1.36 | breitbart | msnbc anchor asks if trump trying to provoke a domestic terror attack for his own gain |
| +1.31 | other | dem operative who oversaw trump rally agitators visited white house 342 times |
| +1.08 | other | fox news has no shame easily duped wingnuts spout phony science and climate change lies |
| +1.06 | breitbart | watch wisconsin athletic official prevents siblings from hugging after high school championship game |
| +1.02 | other | hillary will never survive the trump onslaught it s not fair but it makes her a weak nominee |

**Fake articles scored most "real":**

| Score | Source group | Title / opening |
|---|---|---|
| −1.83 | other | breaking republican majority house caves to obama… → body: "U.S. lawmakers narrowly approved legislation…" (wire text) |
| −1.46 | other | watch president trump channels successful developer days… → body: "WASHINGTON President Trump said on Thursday…" |
| −1.38 | other | follow the money mexican giveaway of millions of flat screen tv s… |
| −1.36 | reuters | concert plus campaign clinton turns to celebrities in homestretch → body: "By Reuters 7:16 pm…" |
| −1.22 | other | europe mounts historic challenge to google s domination of tech services |

- Several confident **false positives are opinion pieces labelled real** (an attack on Fox News
  calling people "wingnuts", "Hillary will never survive…"). By their writing they belong with
  the fake class. Whether that's model error or label noise depends on what "real" is supposed to
  mean, and in this dataset it means "from a site grouped as reliable".
- Several confident **false negatives are wire stories re-posted by "fake" sites** with an
  opinionated headline: the body is Reuters/AP text (`said on Thursday`, `U.S. lawmakers`). The
  content is real news. Only the site makes it "fake". These are effectively **label noise**.

**Explained** (contributions to the score; negative → real, positive → fake):

- *"msnbc anchor asks if trump…"* (real, scored fake): pushed to fake by `?` (+0.13), `this`,
  `trump`, `t`, `daily caller`, `read`; pulled to real by `president donald` (−0.20), `sunday`,
  `saturday`. The question form and a cited "Daily Caller" outweighed the wire-style phrases.
- *"breaking republican majority house caves…"* (fake, scored real): pulled to real by `say`
  (−0.12), `thursday`, `u s`, `trade deal`; pushed to fake by `obama`, `2016`, `hillary`, `break`.
  The re-posted wire text wins.

---

## Decisions (this step)

| Choice | Why | Rejected |
|---|---|---|
| Four hand-made feature groups from the top weights | Readable, testable, tied to the hypotheses from steps 2–6 | Automatic clustering of features (hard to interpret) |
| Ablation by dropping columns and refitting the classifier | Same vocabulary, fast (≈ 100 s for 12 fits) | Re-running the whole pipeline per group |
| Measure on R (macro-F1) and X (ROC-AUC) | Same two lenses as step 6 | R only |
| **Don't** add the new attribution traces to step 3 now | Worth 0.4 pts R / 0.9 pts X AUC; some are content ("via FOX News"); a 4th re-run of steps 3–6 wouldn't change any conclusion | Another round of patterns + re-run (diminishing returns, see step 3) |
| Treat re-posted wire stories labelled fake as label noise, and report them | They follow from source-based labelling; no cleaning can fix them | Relabelling them (we can't verify articles) |

---

## Limits, and what industry uses today

- The groups are hand-made; another grouping would give other numbers. The *pattern* (each
  group alone matters little in-distribution, style matters across sources) is robust.
- Ablation measures reliance in **this** model. A transformer (step 8) might use different
  cues.
- Error slices use the **approximate** source groups from step 4.
- **Industry / research practice:** for linear models, weights and contributions are exact.
  For complex models, tools like **SHAP** and **LIME** estimate per-feature contributions,
  and **counterfactual** tests (change one thing, e.g. remove `!`, and see if the prediction
  flips) check robustness. Slice-based evaluation is standard (e.g. reporting per-group
  error rates in model cards). For label noise, **cleanlab** ("confident learning") flags
  examples whose label disagrees with confident cross-validated predictions.

---

## Check your understanding

1. Removing all four groups costs only 1.2 points in-distribution. Does that mean the model
   doesn't use source information?
2. Why does removing **web style** hurt cross-source AUC more than removing **source traces**?
3. A fake-labelled article whose body is a Reuters wire story gets a strong "real" score. Is
   the model wrong?
4. Why is Breitbart's error rate (21.5%) so much higher than NYT's (0.9%), when both are
   labelled real?

<details>
<summary>Answers</summary>

1. No. It means source information is **redundant**: spread over thousands of ordinary words
   (topics, names, phrasing). Removing a few obvious markers leaves the rest. The 0.50 cross-source
   macro-F1 shows the model still largely recognizes outlets.
2. Source traces are site-specific (`read more: wfb`), so in X, where the validation outlets are
   new, many of them don't occur anyway. Web style (`!`, `watch`, `just`) is shared by many
   fake outlets, so it's one of the few signals that still works on new outlets.
3. By the dataset's labels, yes. By its content, no: the text is real wire news. With
   source-based labels, "fake" means "published on a site grouped as unreliable". The model,
   reading only the text, can't know where it was published. That's label noise from the
   model's point of view.
4. NYT's house style (wire-like attribution, `Mr.`/`Ms.`) is close to Reuters', which dominates
   the real class. Breitbart's style (opinionated, `watch`, `!`, partisan vocabulary) is close to
   the fake class. The model learned styles, and Breitbart's label doesn't match its style.

</details>

---

## Exercise

1. In the notebook, use `an.explain` on the **three** most confident false negatives from the
   `reuters` and `other` groups. For each one, write down the two features that pulled it most
   towards "real".
2. Take one of them and remove the wire-style sentence (e.g. everything after the headline's
   first sentence). Does the prediction flip? This is a small **counterfactual test**.
3. In 2–3 sentences: if this model were used to flag articles for fact-checkers, which kind of
   misinformation would it miss most easily?
