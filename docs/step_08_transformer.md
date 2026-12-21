# Step 8: Fine-tuning a transformer (Google Colab)

## Goal

Fine-tune a pretrained transformer, `distilroberta-base`, on the de-leaked text and
compare it with the step-6 linear SVM, on the **same two validation settings**:

- **R**: random split, train → validation (same outlets on both sides);
- **X**: cross-source, Reuters real + "other" fake → unseen outlets.

Test sets stay untouched. Training needs a GPU, so it runs on Google Colab (free T4); the
code is tested on the laptop first.

> A fake news classifier learns patterns of style, source and topic in *this* dataset.
> It does not check facts.

---

## Concepts

### 1. Transformers and pretraining

A **transformer** reads the whole text at once and builds a representation of every token
*in context*: "bank" next to "river" and "bank" next to "loan" get different vectors. It does
that with **attention** layers, where each token looks at every other token and decides which
ones matter for it.

**Pretraining**: RoBERTa was first trained on about 160 GB of English text (books, Wikipedia,
news, web pages) to fill in masked words. That's how it learned grammar, facts about the world,
and styles of writing, before seeing our task. **DistilRoBERTa** is a smaller copy (6 layers
instead of 12, 82M parameters) trained to imitate it: about twice as fast, slightly less
accurate.

### 2. Fine-tuning

We add a small **classification head** (a 2-output layer) on top, then train the **whole
network** on our labelled articles for a few passes, with a small learning rate (2e-5) so the
pretrained knowledge isn't destroyed. The notebook prints a "LOAD REPORT" saying the
`classifier.*` weights are MISSING: that's this new head, which starts random.

### 3. Subword tokenization

Transformers have a fixed vocabulary of about 50,000 **subword** pieces (byte-pair encoding).
Common words are one piece; rare words are split: `"misinformation"` → `mis`, `information`.
In RoBERTa's tokenizer, `Ġ` marks a piece that starts after a space. So there are no unknown
words, and **case and punctuation are kept**. That's why this model reads the de-leaked text
directly (`deleaked.parquet`), not the lowercased, lemmatized text of steps 5–7.

### 4. Input length and truncation

Attention cost grows with the square of the length, and the model accepts at most 512 tokens.
We use **256 tokens**: the title, then the start of the article, as a pair:

```
<s> title </s></s> first ~210 words of the text </s>
```

On this data a word is about 1.2 tokens, so 81% of articles are cut. The opening of a news
article usually carries its main content and style; the end is lost (including any sign-off
that de-leaking missed, which is a small bonus).

### 5. Why the final model, not the "best checkpoint"

The Trainer evaluates every half epoch. We **don't** pick the best of those checkpoints: that
would be one more choice made on validation (selection bias, step 6). We train for a fixed 2
epochs and use the final model. The intermediate scores are kept only as a learning curve.

---

## What I did

| File | What it contains |
|------|------------------|
| `src/fake_news/transformer.py` | `load_transformer_frame` (kept rows + de-leaked text, from 2 files), `first_words`, `encode` (title/text pairs), `PairDataset`, `make_dataset`, `softmax_class1`, `metrics_fn`, `training_args`, `last_checkpoint` (complete checkpoints only), `run_setting` (train, resume, predict). |
| `tests/test_transformer.py` | 7 tests, including an **end-to-end fine-tuning of a tiny random BERT** with an in-memory tokenizer on CPU (no download): checks the loop, the metrics, the predictions file and checkpoint writing. Also: the text (not the title) is truncated, and interrupted checkpoints are ignored. |
| `notebooks/08_transformer.ipynb` | The Colab notebook (Drive, clone, install, both runs, resume, save). Has a `SMOKE` switch: tiny CPU run for testing. |
| `configs/config.yaml` | New `transformer:` section. |
| `requirements-colab.txt` | `transformers==5.27.1`, `accelerate==1.16.0` (Colab provides torch and the rest). |

**Tested locally before Colab:** the notebook ran top to bottom in `SMOKE` mode with the real
`distilroberta-base` (64 training articles, 4 steps, CPU). That run found two problems, both
fixed:

1. Saving a checkpoint failed because the laptop disk was almost full (a checkpoint with
   optimizer state is about 0.9 GB). Smoke mode now saves no checkpoints; on Colab they go to
   Google Drive.
2. The resume logic then picked up the **half-written** checkpoint and crashed.
   `last_checkpoint` now only accepts checkpoints that contain `trainer_state.json` (written
   last). A Colab disconnect during a save would have caused the same crash.

### Key lines explained

**Pairs, truncating the text** (`encode`):

```python
tokenizer(titles, texts, truncation="longest_first", max_length=256)
```

The tokenizer adds the special tokens and, when the pair is too long, removes tokens from the
longer member, which is always the text. So the title is never cut.

**Pre-cutting** (`first_words(text, 400)`): tokenizing 43k full articles is slow and wasteful
when only 256 tokens are kept. 400 words ≈ 480 tokens, always more than 256, so the cut never
changes the result.

**Resuming** (`run_setting`):

```python
trainer.train(resume_from_checkpoint=last_checkpoint(out_dir))
```

`None` starts from scratch; a checkpoint path restores the model, the optimizer, the learning
rate schedule and the data order, so the run continues as if never interrupted.

**Mixed precision** (`fp16=True` on GPU): most computations in 16-bit floats. About 2× faster on a
T4, same accuracy for fine-tuning.

---

## How to run it (Google Colab)

1. Commit and push the step-8 code to GitHub (`main`): the notebook clones the public repo.
2. In Google Drive, create `MyDrive/fake_news/` and upload:
   - `data/interim/deleaked.parquet` (about 140 MB)
   - `data/processed/splits.parquet` (about 1 MB)
3. Open `notebooks/08_transformer.ipynb` in Colab (File → Open notebook → GitHub, or upload it).
4. Runtime → Change runtime type → **T4 GPU**. Then Runtime → **Run all**, and allow Drive access.
5. If Colab disconnects: reconnect and **Run all** again. Finished runs are skipped; an unfinished
   one resumes from its last checkpoint.
6. When both runs are done, download from `MyDrive/fake_news/step08/`:
   `step08_R_val_predictions.parquet`, `step08_X_val_predictions.parquet`,
   `step08_R_log.json`, `step08_X_log.json`, `step08_transformer_metrics.json`
   into the project's `reports/metrics/`.

Expected time on a free T4: roughly 30–45 minutes per run.

---

## Results

*Pending the Colab run.* Reference, step-6 linear SVM: R macro-F1 **0.9586**; X ROC-AUC
**0.8503**, X macro-F1 **0.5049** (real-class recall 0.207).

---

## Decisions (this step)

| Choice | Why | Rejected |
|---|---|---|
| `distilroberta-base` | Cased, pretrained on web + news text, fits a free T4 at 256 tokens with batch 16 | `roberta-base` (2× slower; optional later), `bert-base-uncased` (loses case) |
| De-leaked **cased** text, title + text as a pair | Transformers use case and punctuation; the pair keeps the title whole | The lowercased, lemmatized step-6 text |
| 256 tokens (title + first ~210 words) | Speed; the opening carries most content | 512 tokens (≈ 3–4× slower) |
| 2 epochs, lr 2e-5, batch 16, warmup 6%, weight decay 0.01 | Standard fine-tuning settings for RoBERTa-size models; no tuning on validation | A hyperparameter search (more selection bias, more GPU time) |
| Final model, no best-checkpoint selection | Avoids another choice made on validation | `load_best_model_at_end` |
| Checkpoints to Drive every half epoch, resume complete checkpoints only | Colab disconnects; interrupted saves must not break resuming | No checkpoints |
| Smoke-test the notebook locally (tiny data, CPU) before Colab | Catches bugs without spending GPU time (it found two) | Debugging directly on Colab |

---

## Limits, and what industry uses today

- One model, one seed, no tuning: a fair *first* comparison, not the best possible transformer.
- Only the first 256 tokens are read.
- A transformer can learn outlet **style** even better than a bag of words. A higher R score
  with no gain on X would mean exactly that.
- **Industry practice:** fine-tuning a pretrained encoder (RoBERTa, DeBERTa-v3, ModernBERT) is the
  standard strong baseline for text classification. Long documents use sliding windows or
  long-context encoders. Results are reported over several seeds because fine-tuning varies from
  run to run. Larger language models are also used zero-shot (no training) as a comparison,
  and for fact-checking proper, systems retrieve evidence and verify claims, which a style
  classifier like this one can't do.

---

## Check your understanding

1. Why does the transformer get the de-leaked *cased* text instead of the step-6 text?
2. What does `truncation="longest_first"` do with a 20-token title and a 900-token article at
   `max_length=256`?
3. Why train for a fixed 2 epochs instead of keeping the checkpoint with the best validation
   score?

<details>
<summary>Answers</summary>

1. Its tokenizer and pretraining were done on normal text. Case ("US" vs "us"), punctuation and
   word forms carry meaning it has learned to use. Lowercasing and lemmatizing would throw that
   away and give it text unlike anything it saw in pretraining.
2. It keeps the whole title and cuts the article to fit: about 256 − 20 − 4 special tokens = 232
   tokens of article.
3. Picking the best of several checkpoints by validation score is another choice made on
   validation, which makes that score optimistic. A fixed number of epochs, chosen in advance,
   keeps the validation score honest.

</details>

---

## Exercise

After the Colab run, in a local notebook:

1. Load `step08_R_val_predictions.parquet` and the SVM's validation scores (re-fit it as in
   step 7). On how many validation articles do the two models **disagree**?
2. Among the disagreements, which model is right more often? Look at 5 of them.
3. Plot the transformer's validation macro-F1 from `step08_R_log.json` (the `eval_macro_f1`
   entries) against the step number. Did it still improve in the second epoch?
