"""Classification metrics and charts shared by every model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def classification_metrics(
    y_true: Any, y_pred: Any, y_score: Any | None, names: dict[int, str]
) -> dict[str, Any]:
    """Accuracy, macro-F1, per-class precision/recall/F1, ROC-AUC and confusion matrix.

    Args:
        y_true, y_pred: True and predicted labels (0/1).
        y_score: Score or probability for class 1 (for ROC-AUC), or None.
        names: Label id -> name, e.g. ``{0: "real", 1: "fake"}``.
    """
    labels = sorted(names)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {
            names[c]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                       "support": int(s[i])}
            for i, c in enumerate(labels)
        },
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    out["roc_auc"] = (
        float(roc_auc_score(y_true, y_score))
        if y_score is not None and len(np.unique(y_true)) == 2 else None
    )
    return out


def metrics_row(model: str, data: str, m: dict[str, Any], positive: str) -> dict[str, Any]:
    """One flat table row from :func:`classification_metrics` (rounded to 4 decimals)."""
    pc = m["per_class"][positive]
    return {
        "model": model,
        "evaluated on": data,
        "accuracy": round(m["accuracy"], 4),
        "macro F1": round(m["macro_f1"], 4),
        f"precision ({positive})": round(pc["precision"], 4),
        f"recall ({positive})": round(pc["recall"], 4),
        "ROC-AUC": None if m["roc_auc"] is None else round(m["roc_auc"], 4),
    }


def confusion_frame(m: dict[str, Any], names: dict[int, str]) -> pd.DataFrame:
    """Confusion matrix as a labelled DataFrame (rows = true, columns = predicted)."""
    labels = [names[c] for c in sorted(names)]
    return pd.DataFrame(
        m["confusion"],
        index=pd.Index([f"true {l}" for l in labels]),
        columns=[f"pred {l}" for l in labels],
    )


def plot_confusions(
    matrices: dict[str, pd.DataFrame], path: Path, title: str = ""
) -> Path:
    """Side-by-side confusion matrices, counts and row percentages in each cell."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(matrices), figsize=(4.2 * len(matrices), 3.8), squeeze=False)
    for ax, (name, cm) in zip(axes[0], matrices.items()):
        v = cm.to_numpy()
        row_pct = v / v.sum(axis=1, keepdims=True) * 100
        ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                ax.text(j, i, f"{v[i, j]:,}\n{row_pct[i, j]:.1f}%", ha="center", va="center",
                        color="white" if row_pct[i, j] > 60 else "black", fontsize=9)
        ax.set_xticks(range(v.shape[1]), cm.columns)
        ax.set_yticks(range(v.shape[0]), cm.index)
        ax.set_title(name, fontsize=10)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
