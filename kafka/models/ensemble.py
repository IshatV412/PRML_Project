"""Multi-label voting ensemble using river online learners.

Models per label:
  1. Hoeffding Adaptive Tree (HAT)
  2. Adaptive Random Forest (ARF)
  3. Online Logistic Regression (SGD)

Prediction = majority vote across the three models for each label.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

from river import forest, linear_model, tree, optim

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def _make_models():
    """Return a dict of {model_name: river_classifier} for a single label."""
    return {
        "hat": tree.HoeffdingAdaptiveTreeClassifier(
            grace_period=50,
            delta=1e-5,
            leaf_prediction="nba",
        ),
        "arf": forest.ARFClassifier(
            n_models=3,
            seed=42,
        ),
        "lr": linear_model.LogisticRegression(
            optimizer=optim.SGD(lr=0.01),
            l2=0.001,
        ),
    }


class MultiLabelEnsemble:
    """One voting ensemble per label — 3 models × 6 labels = 18 models."""

    def __init__(self):
        # {label: {model_name: classifier}}
        self.models: dict[str, dict] = {
            label: _make_models() for label in LABELS
        }

    # ── online learning ──────────────────────────────────────────────
    def learn_one(self, x: dict[str, float], y: dict[str, int]):
        """Train all 18 models on a single observation.

        Args:
            x: feature dict from an embedder.
            y: dict like {"toxic": 1, "severe_toxic": 0, ...}
        """
        for label in LABELS:
            label_val = y.get(label, 0)
            for model in self.models[label].values():
                model.learn_one(x, label_val)

    # ── prediction ───────────────────────────────────────────────────
    def predict_one(self, x: dict[str, float]) -> dict[str, int]:
        """Majority-vote prediction for all 6 labels."""
        preds: dict[str, int] = {}
        for label in LABELS:
            votes = []
            for model in self.models[label].values():
                try:
                    votes.append(model.predict_one(x))
                except Exception:
                    votes.append(0)
            # majority vote (default to 0 on tie)
            preds[label] = 1 if sum(v == 1 for v in votes) >= 2 else 0
        return preds

    def predict_proba_one(self, x: dict[str, float]) -> dict[str, float]:
        """Average predicted probability across the three models per label."""
        probas: dict[str, float] = {}
        for label in LABELS:
            p_sum = 0.0
            n = 0
            for model in self.models[label].values():
                try:
                    dist = model.predict_proba_one(x)
                    p_sum += dist.get(1, 0.0)
                    n += 1
                except Exception:
                    pass
            probas[label] = p_sum / max(n, 1)
        return probas

    # ── persistence ──────────────────────────────────────────────────
    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.models, f)
        print(f"Ensemble saved → {path}")

    def load(self, path: str | Path):
        with open(path, "rb") as f:
            self.models = pickle.load(f)
        print(f"Ensemble loaded ← {path}")

    @classmethod
    def from_file(cls, path: str | Path) -> "MultiLabelEnsemble":
        ens = cls.__new__(cls)
        ens.load(path)
        return ens
