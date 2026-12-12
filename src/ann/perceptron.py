"""Single-layer binary Perceptron classifier for priority triage.

SYNTHETIC DATA - not real university data.
Implements the 7-input Perceptron from the assignment diagram:
inputs x1..x7, weights w1..w7, bias b, step activation, and perceptron learning rule.
"""

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.ann.config import validate_numeric_feature_vector

FEATURE_NAMES = [
    "x1_role",
    "x2_request_type",
    "x3_severity",
    "x4_time_sensitivity",
    "x5_crowd_level",
    "x6_distance",
    "x7_eligibility_hint",
]


class Perceptron:
    """Binary linear threshold classifier predicting Urgent (1) versus Rest (0)."""

    def __init__(self, n_inputs: int = 7, seed: int = 42) -> None:
        """Initialize Perceptron weights and bias with small seeded random values.

        Args:
            n_inputs: Number of input features (default 7).
            seed: Random seed for initialization reproducibility.

        Returns:
            None.
        """
        self.n_inputs = n_inputs
        self.seed = seed
        rng = random.Random(seed)
        # Small seeded random initial weights in [-0.05, 0.05]
        self.weights = [rng.uniform(-0.05, 0.05) for _ in range(n_inputs)]
        self.bias = rng.uniform(-0.05, 0.05)
        self.epoch_errors: List[int] = []

    def compute_weighted_sum(self, x: List[float]) -> float:
        """Calculate linear combination z = sum(w_i * x_i) + b.

        Args:
            x: List of float feature values.

        Returns:
            Weighted sum scalar float.
        """
        features = validate_numeric_feature_vector(x, self.n_inputs)
        return sum(w * xi for w, xi in zip(self.weights, features)) + self.bias

    def step_activation(self, z: float) -> int:
        """Apply unit step threshold activation function.

        Args:
            z: Weighted sum input.

        Returns:
            1 if z >= 0.0 else 0.
        """
        return 1 if z >= 0.0 else 0

    def predict(self, x: List[float]) -> Tuple[int, float]:
        """Predict binary class label and return raw weighted sum.

        Args:
            x: 7-element float feature vector.

        Returns:
            Tuple of (binary_prediction: 0 or 1, weighted_sum: float).
        """
        z = self.compute_weighted_sum(x)
        return self.step_activation(z), z

    def train(
        self,
        X: List[List[float]],
        y: List[int],
        epochs: int = 50,
        lr: float = 0.05,
    ) -> List[int]:
        """Train weights using the classic Rosenblatt Perceptron learning rule.

        Update rule:
            error = y - y_hat
            w_i = w_i + lr * error * x_i
            b = b + lr * error

        Args:
            X: List of training feature vectors.
            y: List of binary training labels (0 or 1).
            epochs: Maximum training passes over the dataset.
            lr: Learning rate scalar.

        Returns:
            List of misclassification counts per epoch.
        """
        self.epoch_errors = []

        for _ in range(epochs):
            total_errors = 0
            for xi, target in zip(X, y):
                y_hat, _ = self.predict(xi)
                error = target - y_hat
                if error != 0:
                    total_errors += 1
                    for i in range(self.n_inputs):
                        self.weights[i] += lr * error * xi[i]
                    self.bias += lr * error

            self.epoch_errors.append(total_errors)
            if total_errors == 0:
                break

        return self.epoch_errors

    def explain(self, x: List[float]) -> Dict[str, Any]:
        """Generate human-readable breakdown of each feature's contribution to the decision.

        Args:
            x: 7-element float feature vector.

        Returns:
            Dictionary with feature contributions, weights, weighted sum, and final class.
        """
        features = validate_numeric_feature_vector(x, self.n_inputs)
        contributions = {}
        for name, w, xi in zip(FEATURE_NAMES, self.weights, features):
            contributions[name] = {
                "input_value": round(xi, 4),
                "weight": round(w, 4),
                "contribution": round(w * xi, 4),
            }

        z = self.compute_weighted_sum(features)
        pred = self.step_activation(z)

        return {
            "model_type": "Perceptron (Binary Linear Classifier)",
            "features": contributions,
            "bias": round(self.bias, 4),
            "weighted_sum": round(z, 4),
            "step_threshold": 0.0,
            "prediction": pred,
            "label": "Urgent" if pred == 1 else "Non-Urgent",
            "explanation": (
                f"Weighted sum z = {z:.4f} is {'greater than or equal to' if z >= 0 else 'less than'} "
                f"threshold 0.0 -> Classified as {'Urgent' if pred == 1 else 'Non-Urgent'}."
            ),
        }

    def save(self, file_path: Path) -> None:
        """Serialize Perceptron weights and configuration to a JSON file.

        Args:
            file_path: Destination Path for model weights.

        Returns:
            None.
        """
        file_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model_type": "Perceptron",
            "n_inputs": self.n_inputs,
            "seed": self.seed,
            "weights": self.weights,
            "bias": self.bias,
            "epoch_errors": self.epoch_errors,
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(self, file_path: Path) -> None:
        """Load Perceptron weights and configuration from a JSON file.

        Args:
            file_path: Path to serialized JSON model file.

        Returns:
            None.

        Raises:
            ValueError: If model file is unreadable, malformed, or dimensions mismatch.
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            n_inputs = int(data["n_inputs"])
            weights = [float(w) for w in data["weights"]]
            bias = float(data["bias"])
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid Perceptron model file '{file_path}': {exc}") from exc

        if n_inputs <= 0 or len(weights) != n_inputs:
            raise ValueError(
                f"Perceptron weight length mismatch in '{file_path}': expected {n_inputs}, got {len(weights)}."
            )

        self.n_inputs = n_inputs
        self.seed = int(data.get("seed", 42))
        self.weights = weights
        self.bias = bias
        self.epoch_errors = list(data.get("epoch_errors", []))
