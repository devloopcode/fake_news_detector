"""Tests for fake_news.transformer.

The last test fine-tunes a *tiny, randomly initialised* BERT with a tokenizer built in
memory, for a few steps on CPU: it checks the whole training loop without downloading
anything. It is skipped if torch/transformers are not installed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fake_news import transformer as tf
from fake_news.config import Config

NAMES = {0: "real", 1: "fake"}


def test_first_words() -> None:
    assert tf.first_words("  a  b\nc d ", 3) == "a b c"
    assert tf.first_words(None, 3) == ""
    assert tf.first_words("   ", 3) == ""


def test_softmax_class1() -> None:
    p = tf.softmax_class1(np.array([[0.0, 0.0], [0.0, 1000.0], [5.0, -5.0]]))
    assert p[0] == pytest.approx(0.5) and p[1] == pytest.approx(1.0) and p[2] < 1e-4


def test_pair_dataset() -> None:
    ds = tf.PairDataset({"input_ids": [[1, 2], [3]], "attention_mask": [[1, 1], [1]]}, [0, 1])
    assert len(ds) == 2 and ds[1] == {"input_ids": [3], "attention_mask": [1], "labels": 1}
    assert "labels" not in tf.PairDataset({"input_ids": [[1]]})[0]


def test_last_checkpoint_skips_incomplete(tmp_path: Path) -> None:
    assert tf.last_checkpoint(tmp_path) is None
    for n in [500, 1500, 1000, 2000]:
        (tmp_path / f"checkpoint-{n}").mkdir()
        if n != 2000:  # checkpoint-2000 was interrupted mid-save: no trainer_state.json
            (tmp_path / f"checkpoint-{n}" / "trainer_state.json").write_text("{}")
    assert tf.last_checkpoint(tmp_path).endswith("checkpoint-1500")


def test_load_transformer_frame(tmp_path: Path) -> None:
    (tmp_path / "p").mkdir(); (tmp_path / "i").mkdir()
    pd.DataFrame({"row_id": [0, 1, 2], "label": [0, 1, 1], "drop_reason": ["", "blank_text", ""],
                  "split_group": [0, -1, 2], "source_group": ["nyt", "", "other"],
                  "split_random": ["train", "", "val"], "split_source": ["test", "", "train"]}
                 ).to_parquet(tmp_path / "p" / "s.parquet")
    pd.DataFrame({"row_id": [2, 1, 0], "title_deleaked": ["T2", "", "T0"],
                  "text_deleaked": ["B2", "", "B0"]}).to_parquet(tmp_path / "i" / "deleaked.parquet")
    cfg = Config(seed=1, root=tmp_path, paths={"processed_dir": tmp_path / "p", "interim_dir": tmp_path / "i"},
                 split={"splits_file": "s.parquet"})
    f = tf.load_transformer_frame(cfg)
    assert f["row_id"].tolist() == [0, 2] and f.loc[1, "title_deleaked"] == "T2"
    assert "drop_reason" not in f.columns


def _tiny_tokenizer(words: list[str]):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
    vocab = {w: i for i, w in enumerate(specials + sorted(set(words)))}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])])
    return PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]")


def test_encode_truncates_the_text_not_the_title() -> None:
    pytest.importorskip("transformers")
    tok = _tiny_tokenizer("title words body text more".split())
    enc = tf.encode(tok, ["title words"], ["body " * 50], max_length=10)
    ids = enc["input_ids"][0]
    assert len(ids) == 10
    assert tok.convert_ids_to_tokens(ids)[:4] == ["[CLS]", "title", "words", "[SEP]"]


def test_run_setting_tiny_model_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import BertConfig, BertForSequenceClassification

    real = ["officials said talks continue today", "the senate voted on the bill"]
    fake = ["you will not believe this shocking video", "wow liberals are furious now"]
    frame = pd.DataFrame({
        "row_id": range(40),
        "label": [0, 1] * 20,
        "title_deleaked": ["news"] * 40,
        "text_deleaked": [real[i % 2] if i % 2 == 0 else fake[i % 2] for i in range(40)],
    })
    words = " ".join(real + fake + ["news"]).split()
    tok = _tiny_tokenizer(words)
    config = BertConfig(vocab_size=len(tok), hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
                        num_labels=2)
    T = {"max_length": 32, "max_words": 30, "epochs": 1, "learning_rate": 1e-2, "batch_size": 8,
         "warmup": 0.0, "weight_decay": 0.0, "eval_every": 0.5}
    out = tf.run_setting(frame, frame.index[:32], frame.index[32:], tok,
                         lambda: BertForSequenceClassification(config), T, tmp_path, NAMES,
                         use_cpu=True, num_train_epochs=30)
    assert set(out["predictions"].columns) == {"row_id", "label", "p_fake"}
    assert len(out["predictions"]) == 8
    assert out["metrics"]["accuracy"] == 1.0          # the toy task is trivially separable
    assert any("eval_macro_f1" in r for r in out["log"])
    assert tf.last_checkpoint(tmp_path) is not None   # checkpoints written for resuming
