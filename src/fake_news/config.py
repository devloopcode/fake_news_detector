"""Load the project configuration and set random seeds.

Typical use (in a notebook or script)::

    from fake_news.config import load_config, set_seed

    cfg = load_config()
    set_seed(cfg.seed)
    df = pd.read_csv(cfg.raw_data_file)
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

CONFIG_RELATIVE_PATH = Path("configs") / "config.yaml"


def find_project_root(start: Path | None = None) -> Path:
    """Return the project root: the first parent folder that contains pyproject.toml.

    Args:
        start: Folder to start searching from. Defaults to this file's folder,
            so it works no matter which folder a notebook is run from.

    Raises:
        FileNotFoundError: If no pyproject.toml is found in any parent folder.
    """
    current = (start or Path(__file__)).resolve()
    for folder in [current, *current.parents]:
        if (folder / "pyproject.toml").is_file():
            return folder
    raise FileNotFoundError("Could not find pyproject.toml in any parent folder.")


@dataclass(frozen=True)
class Config:
    """Typed, read-only view of configs/config.yaml.

    Attributes:
        seed: The single random seed used everywhere.
        root: Absolute path of the project root.
        paths: Folder paths from the YAML, resolved to absolute Paths
            (keys ending in ``_dir``). Other entries (e.g. ``raw_file``) stay strings.
        data: Column names and data settings.
        split: Train/validation/test split settings.
        raw: The full YAML content as a dict, for anything not covered above.
    """

    seed: int
    root: Path
    paths: dict[str, Any] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)
    split: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def raw_data_file(self) -> Path:
        """Absolute path of the raw dataset file."""
        return self.paths["raw_dir"] / self.paths["raw_file"]


def load_config(path: str | Path | None = None) -> Config:
    """Read the YAML config and return a :class:`Config`.

    Args:
        path: Path to a YAML file. Defaults to ``<project root>/configs/config.yaml``.

    Returns:
        A Config whose ``*_dir`` paths are absolute, resolved against the project root.
    """
    root = find_project_root()
    config_path = Path(path) if path is not None else root / CONFIG_RELATIVE_PATH
    with open(config_path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    paths: dict[str, Any] = {}
    for key, value in raw.get("paths", {}).items():
        # Folder entries become absolute Paths; file names stay as plain strings.
        paths[key] = root / value if key.endswith("_dir") else value

    return Config(
        seed=int(raw["seed"]),
        root=root,
        paths=paths,
        data=dict(raw.get("data", {})),
        split=dict(raw.get("split", {})),
        raw=raw,
    )


def set_seed(seed: int) -> None:
    """Fix random seeds for Python, NumPy and (if installed) PyTorch.

    scikit-learn has no global seed: pass ``random_state=cfg.seed`` to its
    functions and estimators explicitly.

    Args:
        seed: The seed value, normally ``load_config().seed``.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
