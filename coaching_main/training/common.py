"""Shared helpers for the training scripts.

Every script here is expected to be reproducible and honest: fixed seed,
a held-out split it never trains on, metrics printed before anything is
written, and a refusal to overwrite a shipped artifact with a model that
is worse than the heuristic it replaces.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

#: One seed for every script, so a rerun reproduces the same split.
SEED = 20261202


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def report_classification(
    y_true: Sequence, y_pred: Sequence, labels: Sequence[str]
) -> Dict[str, float]:
    """Print accuracy, macro-F1, per-class F1 and a confusion matrix.

    Returns the headline numbers so the caller can gate on them.
    """
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
    )

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print("\n" + classification_report(
        y_true, y_pred, target_names=list(labels), zero_division=0, digits=3
    ))

    print("Confusion matrix (rows = true, cols = predicted):")
    matrix = confusion_matrix(y_true, y_pred)
    width = max(len(name) for name in labels) + 1
    print(" " * width + "".join(f"{name[:6]:>7}" for name in labels))
    for name, row in zip(labels, matrix, strict=True):
        print(f"{name:<{width}}" + "".join(f"{value:>7}" for value in row))

    print(f"\naccuracy {accuracy:.3f}   macro-F1 {macro_f1:.3f}")
    return {"accuracy": float(accuracy), "macro_f1": float(macro_f1)}


def enforce_floor(metrics: Dict[str, float], key: str, floor: float, what: str) -> None:
    """Abort rather than ship a model that is worse than what it replaces.

    The heuristics in ``backend/analysis`` are hand-tuned and genuinely
    decent on coaching dialogue. Replacing one with a trained model that
    scores below this floor would be a regression dressed up as progress.
    """
    value = metrics.get(key, 0.0)
    if value < floor:
        print(
            f"\nREFUSING TO WRITE: {what} scored {key}={value:.3f}, "
            f"below the {floor:.2f} floor. The heuristic stays in place.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    print(f"\n{what}: {key}={value:.3f} clears the {floor:.2f} floor.")


def write_metrics(path: Path, payload: Dict) -> None:
    """Record metrics next to the artifact, so a model's quality is checkable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {path.relative_to(PROJECT_ROOT)}")


def stratified_split(
    texts: List[str], labels: List[str], test_size: float = 0.2
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Train/test split that keeps the class balance in both halves."""
    from sklearn.model_selection import train_test_split

    return train_test_split(
        texts, labels, test_size=test_size, random_state=SEED, stratify=labels
    )


def summarise_labels(labels: Iterable[str]) -> None:
    from collections import Counter

    counts = Counter(labels)
    total = sum(counts.values())
    print(f"{total} examples across {len(counts)} classes:")
    for name, count in counts.most_common():
        print(f"  {name:<14} {count:>6}  ({count / total:.1%})")
