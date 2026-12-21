# Decisions log

Every important choice, in order. Newest at the bottom.

| Date | Step | Choice | Reason |
|------|------|--------|--------|
| 2026-12-19 | 0 | Use the existing folder `fake_news/` as the project root instead of creating a `fake-news-nlp/` subfolder | The dataset and your files are already here, and a nested folder would just add one more `cd`. |
| 2026-12-19 | 0 | "src layout": code in `src/fake_news/`, installed with `pip install -e .` | Notebooks and tests import the same code, and the import only works through the installed package, so you can't accidentally import a stale copy. |
| 2026-12-19 | 0 | Create package modules only when their step needs them (only `__init__.py` and `config.py` for now) | Empty placeholder files carry no information and make the tree look more finished than it is. Each module arrives with its tests and its doc. |
| 2026-12-19 | 0 | One `seed: 42` in `configs/config.yaml`, applied with `set_seed()` and passed as `random_state` to scikit-learn | One source of truth for randomness makes results reproducible. 42 is just a convention, and any fixed number works. |
| 2026-12-19 | 0 | Config as YAML + a small frozen dataclass (`Config`), not Hydra/OmegaConf | The project is small. YAML + PyYAML is enough to learn the idea without an extra framework. |
| 2026-12-19 | 0 | Pin exact versions (`==`) in requirements.txt | Different library versions can give slightly different results (e.g. default solver changes in scikit-learn). |
| 2026-12-19 | 0 | Raw data, generated data and models are git-ignored | They are large and can be re-downloaded or rebuilt. Git is for code and docs. |
| 2026-12-19 | 1 | Moved `WELFake_Dataset.csv` from the project root into `data/raw/` (checksum identical before and after) | The config and the "raw is read-only" rule expect raw data in `data/raw/`. The file content was not changed. |
| 2026-12-19 | 1 | Rename the unnamed first column to `row_id` when loading (in memory only) | It is a 0..n-1 row number. Kept as a stable ID for tracing and for split indices, never as a feature. |
| 2026-12-19 | 1 | Count blank strings as "no usable text" alongside NaN | 744 blank texts vs 39 NaN. |
| 2026-12-19 | 1 | Treat the dataset as English | langdetect: 99.08% of non-blank texts are English. Non-English texts (mostly label 1) are flagged for step 2. |
| 2026-12-19 | 1 | Refer to labels as "label 0 / label 1" until the owner confirms their meaning | The data suggests 0 = real, 1 = fake, but the commonly published description says the opposite. |
| 2026-12-19 | 1 | Added `src/fake_news/eda.py` (not in the target structure) | Keeps exploration helpers separate from loading (`data.py`) and cleaning (`preprocess.py`). |
| 2026-12-20 | 2 | Label mapping **0 = real, 1 = fake** (confirmed by the owner); stored in `config.yaml` as `label_names`, `positive_label: 1` | The data's evidence ("(Reuters)" in 60.71% of label 0). This is the opposite of the commonly published WELFake description. |
| 2026-12-20 | 2 | Dataset source: Kaggle (licence still to confirm) | Confirmed by the owner. |
| 2026-12-20 | 2 | Leakage measured with regex patterns + purity/coverage, without training any model | Transparent, and avoids using the future test set to make decisions. |
| 2026-12-20 | 2 | Near-duplicates: MinHash (128 permutations, 5-word shingles), Jaccard ≥ 0.8 | Standard document-dedup setting. 41 s on the full data. |
| 2026-12-20 | 2 | Shortcut "rule" = ≥ 100 matches and purity ≥ 0.99 | Counts only near-perfect, common shortcuts. |
| 2026-12-20 | 2 | **Proposed** removals R1–R6, T1–T6, H1–H3 (see step 2 doc). **Pending the owner's decision.** | 14 rules label 74.40% of the dataset with 99.95% accuracy without reading content. |
| 2026-12-20 | 2→3 | Proposal R1–R4, R6, T1–T6, H1–H3 **approved by the owner**; R5 (drop short texts) and H4 (remove ALL-CAPS/`!`) rejected, as recommended | Recorded in `config.yaml` (`preprocess:` comment). Text rules are applied in step 3, row rules in step 4. |
| 2026-12-20 | 3 | Two layers: **de-leaking** (case kept, so it can be re-audited with the step-2 regexes) then **normalization** (the model input) | One stage you can check with the same tools as step 2, one you feed to models. |
| 2026-12-20 | 3 | Defaults: lowercase, keep numbers, remove punctuation except `!`/`?` (kept as tokens), **no stopword removal, no lemmatization** | TF-IDF already down-weights common words. Lemmatization cuts the vocabulary by 14% but loses tense/number nuance and is slow; it stays available as a flag to test in step 6. `!`/`?` kept per H4. |
| 2026-12-20 | 3 | Extended T1/T5/H1 with patterns found by re-auditing the **cleaned** text (Reuters/SAP sponsor notes, Reuters credit lines, NYT briefing lines, Breitbart author bios, We Are Change/Shadowproof/ACR/21WIRE/Daily Mail footers, The Onion's double title suffix) | Same categories as the approved rules: each is single-class (purity ≥ 0.98) publishing boilerplate. |
| 2026-12-20 | 3 | Fixed two truncation bugs in the "Follow X on Twitter" sign-off (it cut an e-mail and a word in half, leaving `eitbart. com` / `ook`) | A half-removed fingerprint is still a fingerprint. E-mails now go first, and the regex ends at a sentence end or handle. |
| 2026-12-20 | 3 | **Stopped** adding patterns once each remaining repeated edge covered ≤ ~0.2% of rows (author bios, NYT briefing format, donation footers) | Diminishing returns. What's left is checked through the model's top features in step 7 and the source-based split in step 4. |
| 2026-12-20 | 3 | Save **all** 72,134 rows to `data/processed/clean.parquet` with helper columns (`blank_text`, `lang`, `near_dup_group`); rows are dropped in step 4 | Keeps step 3 about text and step 4 about rows, as planned, and every decision stays traceable by `row_id`. |
| 2026-12-20 | 3 | Rebuilt the project `.venv` with `uv` (Python 3.14); added `nltk` and `pyarrow` to requirements | The old `.venv` had never finished installing (no pip, empty site-packages). |
| 2026-12-21 | 4 | Drop rows in a fixed order (blank → non-English → mixed group → near-dup copy → empty after cleaning → exact dup after cleaning), one reason per row; 61,101 of 72,134 kept | Counts add up exactly; mixed-label groups dropped whole (R3). |
| 2026-12-21 | 4 | Keep `lang == "unknown"` rows (49 after filtering) | Too short for langdetect, not shown to be non-English. |
| 2026-12-21 | 4 | Random split 70/15/15, stratified by label, grouped by near-duplicate groups at Jaccard ≥ 0.5 on cleaned text (R6) | After dedup the 0.8 groups are all singletons; 0.5 also keeps rewritten stories on one side (largest group: 20). |
| 2026-12-21 | 4 | Source split: test = NYT + Breitbart (real) + "Featured image"/Getty sites (fake), sources inferred from step-2 raw fingerprints | Balanced 17k test of unseen outlets; holding out Reuters would leave too little real data to train. Approximate: unflagged articles from those sites can remain in train. |
| 2026-12-21 | 4 | Report macro-F1 and per-class metrics from step 5, not accuracy alone | Dedup shifted balance to 56.13% real / 43.87% fake; always predicting "real" now scores 56%. |
| 2026-12-21 | 5 | Baseline = TF-IDF (1–2-grams, `min_df=3`, `max_df=0.95`, `sublinear_tf`) + logistic regression (`alpha=1.0`, `solver=lbfgs`), token pattern `\S+` | Standard explainable baseline; keeps the step-3 tokens (`!`, `?`, `t`). Solver written out because `auto` may change between versions. |
| 2026-12-21 | 5 | Until the final step, evaluate on validation only; main metric macro-F1 | Test sets are used once. Classes are 56/44. |
| 2026-12-21 | 5 | Fixed a missed T3 leak: domains stored with a space (`nytimes. com`, `pic. twitter. com/…`, 1,194 real vs 12 fake articles); re-ran steps 3–5 | Found as top "real" features (`pic twitter`). Splits unchanged; macro-F1 0.9394 → 0.9373. |
| 2026-12-21 | 5 | Keep `via`, `0` (share counters), `breitbart`/`reuters` as words for now | Mix of content and site style; measured systematically in step 7 rather than patched one by one. |
| 2026-12-21 | 6 | Added a cross-source validation (X): train Reuters real + "other" fake, validate "other" real + `[VIDEO]`-title sites + 21WIRE, from the source split's train + val only | Random validation can't show transfer to new outlets; the source test stays untouched. |
| 2026-12-21 | 6 | **Selection rule changed after the first run**: from "mean of R and X macro-F1" to "best R macro-F1; within 0.002, best X ROC-AUC, then larger alpha" | The first rule picked naive Bayes (0.84 R, worst X ranking) through a threshold effect: on new outlets, macro-F1 at a fixed threshold measures threshold drift. Both rules and outcomes are recorded. |
| 2026-12-21 | 6 | Chosen: lemmatized text, word 1-2 TF-IDF, linear SVM, alpha 0.1 (C = 10); stored in `config.yaml` `model:` | Rule outcome. Tied within noise (±0.002) with the default text; +2.1 pts R macro-F1 and +3.8 pts X ROC-AUC over the step-5 baseline. |
| 2026-12-21 | 6 | Model text rebuilt from `deleaked.parquet` (`experiments.model_texts`) instead of changing `preprocess.lemmatize` | Keeps the step 3–4 outputs and splits unchanged. |
| 2026-12-21 | 6 | One feature matrix in memory at a time | The first run ran out of memory on the 8 GB laptop. |
| 2026-12-21 | 7 | Analysed the chosen model with 4 hand-made feature groups (source traces, wire style, web style, topic and time) and ablation (drop columns, refit) on R and X | Readable and testable; measures reliance, not just weight size. |
| 2026-12-21 | 7 | **Did not** add the newly found attribution traces (`Read more: X`, `Source: X`, `via X`, `https: .`, share counters) to step 3 | Worth 0.44 pts R macro-F1 / 0.87 pts X ROC-AUC; some are content ("via FOX News"); another re-run of steps 3–6 wouldn't change any conclusion. Documented as a known residual. |
| 2026-12-21 | 7 | Wire stories re-posted by "fake" sites are reported as label noise, not relabelled | They follow from source-based labelling; articles can't be verified here. |
