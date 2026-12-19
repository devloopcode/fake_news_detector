"""Tests for fake_news.config."""

import random
from pathlib import Path

import numpy as np

from fake_news.config import find_project_root, load_config, set_seed


def test_find_project_root_contains_pyproject() -> None:
    root = find_project_root()
    assert (root / "pyproject.toml").is_file()


def test_load_config_reads_seed_and_paths() -> None:
    cfg = load_config()
    assert isinstance(cfg.seed, int)
    assert cfg.paths["raw_dir"].is_absolute()
    assert cfg.paths["raw_dir"] == cfg.root / "data" / "raw"
    assert cfg.raw_data_file.name == cfg.paths["raw_file"]


def test_load_config_from_custom_file(tmp_path: Path) -> None:
    custom = tmp_path / "custom.yaml"
    custom.write_text("seed: 7\npaths:\n  models_dir: models\n  raw_file: x.csv\n")
    cfg = load_config(custom)
    assert cfg.seed == 7
    assert cfg.paths["models_dir"] == cfg.root / "models"
    assert cfg.paths["raw_file"] == "x.csv"


def test_set_seed_makes_random_reproducible() -> None:
    set_seed(123)
    a = (random.random(), np.random.rand())
    set_seed(123)
    b = (random.random(), np.random.rand())
    assert a == b
