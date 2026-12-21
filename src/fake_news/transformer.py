"""Fine-tuning a pretrained transformer (step 8). Meant to run on a GPU (Google Colab).

The model reads the **de-leaked, cased** text from step 3 (``deleaked.parquet``), not the
lowercased bag-of-words input: transformers have their own subword tokenizer and use case
and punctuation as context.

PyTorch and ``transformers`` are imported inside the functions that need them, so the rest
of the package works without them.

Typical use (see ``notebooks/08_transformer.ipynb``)::

    frame = load_transformer_frame(cfg)
    tok = AutoTokenizer.from_pretrained(T["model_name"])
    result = run_setting(frame, train_idx, val_idx, tok, model_init, T, out_dir, names)
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fake_news.evaluate import classification_metrics

_SPACES = re.compile(r"\s+")


def load_transformer_frame(cfg: Any) -> pd.DataFrame:
    """Kept rows (step 4) with labels, split columns and the de-leaked title/text.

    Needs only ``data/processed/splits.parquet`` and ``data/interim/deleaked.parquet``
    (the two files uploaded to Colab).
    """
    splits = pd.read_parquet(cfg.paths["processed_dir"] / cfg.split["splits_file"])
    deleaked = pd.read_parquet(cfg.paths["interim_dir"] / "deleaked.parquet")
    kept = splits[splits["drop_reason"].eq("")].drop(columns="drop_reason")
    frame = kept.merge(deleaked, on="row_id", how="left", validate="one_to_one")
    return frame.reset_index(drop=True)


def first_words(text: object, n: int) -> str:
    """Whitespace-tidied text cut to its first ``n`` words.

    Cutting before tokenizing makes tokenization much faster; the tokenizer then
    truncates exactly at ``max_length`` tokens. ``n`` must be large enough that the
    cut never bites first (roughly max_length tokens ≈ 0.75 × max_length words).
    """
    if not isinstance(text, str):
        return ""
    words = _SPACES.sub(" ", text).strip().split(" ")
    return " ".join(words[:n]) if words != [""] else ""


def encode(tokenizer: Any, titles: list[str], texts: list[str], max_length: int) -> dict[str, list]:
    """Tokenize (title, text) **pairs**, truncating the longer one (in practice, the text).

    The tokenizer adds its own special tokens: ``<s> title </s></s> text </s>`` for
    RoBERTa models, ``[CLS] title [SEP] text [SEP]`` for BERT models.
    """
    return tokenizer(titles, texts, truncation="longest_first", max_length=max_length)


class PairDataset:
    """A PyTorch-style dataset of pre-tokenized examples (plus labels if given)."""

    def __init__(self, encodings: dict[str, list], labels: list[int] | None = None) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, i: int) -> dict[str, Any]:
        item = {k: v[i] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[i])
        return item


def make_dataset(frame: pd.DataFrame, idx: Any, tokenizer: Any, T: dict[str, Any],
                 label_col: str = "label") -> PairDataset:
    """Tokenize the rows ``idx`` of ``frame`` (title_deleaked, text_deleaked)."""
    rows = frame.loc[idx]
    titles = [first_words(t, 60) for t in rows["title_deleaked"]]
    texts = [first_words(t, int(T["max_words"])) for t in rows["text_deleaked"]]
    enc = encode(tokenizer, titles, texts, int(T["max_length"]))
    return PairDataset(enc, rows[label_col].astype(int).tolist())


def softmax_class1(logits: np.ndarray) -> np.ndarray:
    """Probability of class 1 from 2-column logits (numerically stable softmax)."""
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


def metrics_fn(names: dict[int, str]) -> Callable[[Any], dict[str, float]]:
    """A ``compute_metrics`` function for the Trainer: macro-F1, accuracy, ROC-AUC."""

    def compute(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred.predictions, eval_pred.label_ids
        logits = logits[0] if isinstance(logits, tuple) else logits
        p1 = softmax_class1(np.asarray(logits))
        m = classification_metrics(labels, (p1 > 0.5).astype(int), p1, names)
        return {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "roc_auc": m["roc_auc"] or 0.0}

    return compute


def training_args(out_dir: Path, T: dict[str, Any], seed: int, **overrides: Any) -> Any:
    """``TrainingArguments`` from the config's ``transformer:`` section.

    Evaluates and saves a checkpoint every ``eval_every`` (fraction of all steps), so a
    Colab disconnect can resume. The **final** model is used (no best-checkpoint picking,
    which would be one more choice made on validation).
    """
    import torch
    from transformers import TrainingArguments

    on_gpu = torch.cuda.is_available()
    args = {
        "output_dir": str(out_dir),
        "num_train_epochs": float(T["epochs"]),
        "learning_rate": float(T["learning_rate"]),
        "per_device_train_batch_size": int(T["batch_size"]),
        "per_device_eval_batch_size": int(T["batch_size"]) * 2,
        "weight_decay": float(T["weight_decay"]),
        "warmup_steps": float(T["warmup"]),
        "eval_strategy": "steps",
        "eval_steps": float(T["eval_every"]),
        "save_strategy": "steps",
        "save_steps": float(T["eval_every"]),
        "save_total_limit": 2,
        "logging_steps": 50,
        "fp16": on_gpu,
        "seed": seed,
        "data_seed": seed,
        "report_to": "none",
        "dataloader_num_workers": 2 if on_gpu else 0,
    }
    args.update(overrides)
    return TrainingArguments(**args)


def last_checkpoint(out_dir: Path) -> str | None:
    """Path of the latest **complete** ``checkpoint-*`` folder in ``out_dir``, or None.

    A checkpoint is complete when ``trainer_state.json`` exists (it is written last). A
    folder without it was interrupted mid-save (disconnect, full disk) and is ignored.
    """
    cps = [c for c in Path(out_dir).glob("checkpoint-*") if (c / "trainer_state.json").is_file()]
    cps.sort(key=lambda c: int(c.name.split("-")[-1]))
    return str(cps[-1]) if cps else None


def run_setting(
    frame: pd.DataFrame,
    train_idx: Any,
    val_idx: Any,
    tokenizer: Any,
    model_init: Callable[[], Any],
    T: dict[str, Any],
    out_dir: Path,
    names: dict[int, str],
    seed: int = 42,
    label_col: str = "label",
    **arg_overrides: Any,
) -> dict[str, Any]:
    """Fine-tune on ``train_idx``, evaluate on ``val_idx``; resume from a checkpoint if any.

    Returns ``{"metrics": ..., "predictions": DataFrame(row_id, label, p_fake), "log": [...]}``.
    """
    from transformers import DataCollatorWithPadding, Trainer, set_seed

    set_seed(seed)
    train_ds = make_dataset(frame, train_idx, tokenizer, T, label_col)
    val_ds = make_dataset(frame, val_idx, tokenizer, T, label_col)
    trainer = Trainer(
        model=model_init(),
        args=training_args(out_dir, T, seed, **arg_overrides),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
        compute_metrics=metrics_fn(names),
    )
    trainer.train(resume_from_checkpoint=last_checkpoint(out_dir))
    out = trainer.predict(val_ds)
    logits = out.predictions[0] if isinstance(out.predictions, tuple) else out.predictions
    p1 = softmax_class1(np.asarray(logits))
    y = frame.loc[val_idx, label_col].to_numpy()
    metrics = classification_metrics(y, (p1 > 0.5).astype(int), p1, names)
    preds = pd.DataFrame({"row_id": frame.loc[val_idx, "row_id"].to_numpy(), label_col: y, "p_fake": p1})
    return {"metrics": metrics, "predictions": preds, "log": trainer.state.log_history, "trainer": trainer}
