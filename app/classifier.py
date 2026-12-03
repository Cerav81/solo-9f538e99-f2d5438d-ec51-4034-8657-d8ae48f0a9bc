"""A small binary logistic-regression classifier implemented with NumPy only.

Weights are carried across rounds: ``weights``/``bias`` survive after a round
finishes and the next round continues training from them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LEARNING_RATE = 0.05


@dataclass
class TrainResult:
    batch_size: int
    loss: float
    accuracy: float


class LogisticClassifier:
    def __init__(self, n_features: int = 4) -> None:
        # Deterministic initial weights so cross-round continuity is testable.
        self.weights = np.zeros(n_features, dtype=np.float64)
        self.bias = 0.0
        self.update_steps = 0

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(x @ self.weights + self.bias)))

    def train_batch(self, x: np.ndarray, y: np.ndarray) -> TrainResult:
        """One gradient-descent step; works for full and short tail batches."""
        batch_size = x.shape[0]
        probs = self.predict_proba(x)
        # Mean binary cross-entropy for display only.
        eps = 1e-12
        loss = float(
            -np.mean(y * np.log(probs + eps) + (1.0 - y) * np.log(1.0 - probs + eps))
        )
        grad_w = (x.T @ (probs - y)) / batch_size
        grad_b = float(np.mean(probs - y))
        self.weights -= LEARNING_RATE * grad_w
        self.bias -= LEARNING_RATE * grad_b
        self.update_steps += 1
        accuracy = float(np.mean(((probs >= 0.5).astype(int) == y).astype(float)))
        return TrainResult(batch_size=batch_size, loss=loss, accuracy=accuracy)

    def snapshot(self) -> dict:
        return {
            "weights": [float(w) for w in self.weights],
            "bias": float(self.bias),
            "update_steps": int(self.update_steps),
        }

    def restore(self, weights: list[float], bias: float,
                update_steps: int) -> None:
        """Restore weights/bias/step count (round rollback, restart)."""
        self.weights = np.array(weights, dtype=np.float64)
        self.bias = float(bias)
        self.update_steps = int(update_steps)
