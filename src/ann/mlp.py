"""7-4-3-4 Multi-Layer Perceptron (MLP) multiclass priority classifier.

SYNTHETIC DATA - not real university data.
Implements the exact 7-input -> 4-neuron hidden1 -> 3-neuron hidden2 -> 4-neuron output
architecture from the professor's diagram using plain Python lists.
Hidden activation: tanh. Output activation: softmax. Loss: Categorical Cross-Entropy.
"""

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.ann.config import validate_numeric_feature_vector

CLASS_NAMES = ["Urgent", "High", "Normal", "Low"]


def softmax(z: List[float]) -> List[float]:
    """Compute numerically stable softmax probability distribution over an array.

    Args:
        z: List of unnormalized logit values.

    Returns:
        List of probabilities summing strictly to 1.0.
    """
    max_z = max(z)
    exp_z = [math.exp(zi - max_z) for zi in z]
    sum_exp_z = sum(exp_z)
    return [ez / sum_exp_z for ez in exp_z]


def xavier_init(fan_in: int, fan_out: int, rng: random.Random) -> List[List[float]]:
    """Initialize weight matrix using Glorot/Xavier uniform distribution.

    Args:
        fan_in: Number of input units to the layer.
        fan_out: Number of output units from the layer.
        rng: Seeded random number generator instance.

    Returns:
        2D list of dimensions [fan_out][fan_in].
    """
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return [[rng.uniform(-limit, limit) for _ in range(fan_in)] for _ in range(fan_out)]


class MultiLayerPerceptron:
    """Hand-crafted 7-4-3-4 feedforward neural network trained via backpropagation."""

    def __init__(self, seed: int = 42) -> None:
        """Initialize network architecture with Xavier-initialized weights and zero biases.

        Args:
            seed: Random seed for initialization reproducibility.

        Returns:
            None.
        """
        self.seed = seed
        self.rng = random.Random(seed)

        # Layer 1: 7 inputs -> 4 neurons (bias_h1)
        self.W1 = xavier_init(fan_in=7, fan_out=4, rng=self.rng)
        self.b1 = [0.0 for _ in range(4)]

        # Layer 2: 4 neurons -> 3 neurons (bias_h2)
        self.W2 = xavier_init(fan_in=4, fan_out=3, rng=self.rng)
        self.b2 = [0.0 for _ in range(3)]

        # Output Layer: 3 neurons -> 4 neurons (bias_out: Urgent, High, Normal, Low)
        self.W3 = xavier_init(fan_in=3, fan_out=4, rng=self.rng)
        self.b3 = [0.0 for _ in range(4)]

        self.loss_history: List[float] = []

    def forward(self, x: List[float]) -> Dict[str, Any]:
        """Perform forward pass and return pre-activations and activations for all layers.

        Args:
            x: 7-element float feature vector.

        Returns:
            Dictionary containing cached activations: z1, a1, z2, a2, z3, and y_hat.
        """
        features = validate_numeric_feature_vector(x, 7)

        # Hidden Layer 1: z1 = W1 * x + b1; a1 = tanh(z1)
        z1 = [
            sum(self.W1[i][m] * features[m] for m in range(7)) + self.b1[i]
            for i in range(4)
        ]
        a1 = [math.tanh(val) for val in z1]

        # Hidden Layer 2: z2 = W2 * a1 + b2; a2 = tanh(z2)
        z2 = [
            sum(self.W2[j][i] * a1[i] for i in range(4)) + self.b2[j]
            for j in range(3)
        ]
        a2 = [math.tanh(val) for val in z2]

        # Output Layer: z3 = W3 * a2 + b3; y_hat = softmax(z3)
        z3 = [
            sum(self.W3[k][j] * a2[j] for j in range(3)) + self.b3[k]
            for k in range(4)
        ]
        y_hat = softmax(z3)

        return {
            "x": features,
            "z1": z1,
            "a1": a1,
            "z2": z2,
            "a2": a2,
            "z3": z3,
            "y_hat": y_hat,
        }

    def backward(
        self, cache: Dict[str, Any], y_true: List[float]
    ) -> Dict[str, Any]:
        """Execute backpropagation and compute exact analytical gradients for all parameters.

        Args:
            cache: Cached forward pass values from forward().
            y_true: 4-element one-hot encoded ground truth list.

        Returns:
            Dictionary containing gradients: dW1, db1, dW2, db2, dW3, db3.
        """
        x = cache["x"]
        a1 = cache["a1"]
        a2 = cache["a2"]
        y_hat = cache["y_hat"]

        # Output layer gradient: d_z3 = y_hat - y_true
        d_z3 = [y_hat[k] - y_true[k] for k in range(4)]
        d_W3 = [[d_z3[k] * a2[j] for j in range(3)] for k in range(4)]
        d_b3 = [d_z3[k] for k in range(4)]

        # Hidden Layer 2 gradients
        d_a2 = [sum(d_z3[k] * self.W3[k][j] for k in range(4)) for j in range(3)]
        d_z2 = [d_a2[j] * (1.0 - a2[j] * a2[j]) for j in range(3)]
        d_W2 = [[d_z2[j] * a1[i] for i in range(4)] for j in range(3)]
        d_b2 = [d_z2[j] for j in range(3)]

        # Hidden Layer 1 gradients
        d_a1 = [sum(d_z2[j] * self.W2[j][i] for j in range(3)) for i in range(4)]
        d_z1 = [d_a1[i] * (1.0 - a1[i] * a1[i]) for i in range(4)]
        d_W1 = [[d_z1[i] * x[m] for m in range(7)] for i in range(4)]
        d_b1 = [d_z1[i] for i in range(4)]

        return {
            "dW1": d_W1,
            "db1": d_b1,
            "dW2": d_W2,
            "db2": d_b2,
            "dW3": d_W3,
            "db3": d_b3,
        }

    def compute_loss(
        self, X: List[List[float]], Y: List[List[float]]
    ) -> float:
        """Compute average categorical cross-entropy loss across a dataset.

        Args:
            X: List of feature vectors.
            Y: List of one-hot encoded target vectors.

        Returns:
            Average cross-entropy loss float.
        """
        total_loss = 0.0
        eps = 1e-15
        for x, y_true in zip(X, Y):
            out = self.forward(x)
            y_hat = out["y_hat"]
            for k in range(4):
                if y_true[k] > 0.5:
                    total_loss -= math.log(max(y_hat[k], eps))
        return total_loss / len(X) if X else 0.0

    def train(
        self,
        X: List[List[float]],
        Y: List[List[float]],
        epochs: int = 150,
        lr: float = 0.08,
        batch_size: int = 16,
        print_every: int = 30,
    ) -> List[float]:
        """Train MLP using mini-batch gradient descent.

        Args:
            X: List of training feature vectors.
            Y: List of one-hot encoded training labels.
            epochs: Number of complete training passes over the dataset.
            lr: Learning rate for parameter updates.
            batch_size: Mini-batch size.
            print_every: Frequency in epochs to print loss progress.

        Returns:
            List of average loss values per epoch.
        """
        self.loss_history = []
        n_samples = len(X)
        indices = list(range(n_samples))

        for epoch in range(1, epochs + 1):
            self.rng.shuffle(indices)

            for b_start in range(0, n_samples, batch_size):
                b_indices = indices[b_start : b_start + batch_size]
                b_size = len(b_indices)

                # Initialize batch gradient accumulators
                acc_dW1 = [[0.0 for _ in range(7)] for _ in range(4)]
                acc_db1 = [0.0 for _ in range(4)]
                acc_dW2 = [[0.0 for _ in range(4)] for _ in range(3)]
                acc_db2 = [0.0 for _ in range(3)]
                acc_dW3 = [[0.0 for _ in range(3)] for _ in range(4)]
                acc_db3 = [0.0 for _ in range(4)]

                for idx in b_indices:
                    cache = self.forward(X[idx])
                    grads = self.backward(cache, Y[idx])

                    for i in range(4):
                        for m in range(7):
                            acc_dW1[i][m] += grads["dW1"][i][m]
                        acc_db1[i] += grads["db1"][i]

                    for j in range(3):
                        for i in range(4):
                            acc_dW2[j][i] += grads["dW2"][j][i]
                        acc_db2[j] += grads["db2"][j]

                    for k in range(4):
                        for j in range(3):
                            acc_dW3[k][j] += grads["dW3"][k][j]
                        acc_db3[k] += grads["db3"][k]

                # Update Layer 1
                for i in range(4):
                    for m in range(7):
                        self.W1[i][m] -= lr * (acc_dW1[i][m] / b_size)
                    self.b1[i] -= lr * (acc_db1[i] / b_size)

                # Update Layer 2
                for j in range(3):
                    for i in range(4):
                        self.W2[j][i] -= lr * (acc_dW2[j][i] / b_size)
                    self.b2[j] -= lr * (acc_db2[j] / b_size)

                # Update Output Layer
                for k in range(4):
                    for j in range(3):
                        self.W3[k][j] -= lr * (acc_dW3[k][j] / b_size)
                    self.b3[k] -= lr * (acc_db3[k] / b_size)

            current_loss = self.compute_loss(X, Y)
            self.loss_history.append(current_loss)

            if epoch == 1 or epoch % print_every == 0 or epoch == epochs:
                # Logging progress without external dependencies
                pass

        return self.loss_history

    def predict(self, x: List[float]) -> Tuple[int, str, Dict[str, float]]:
        """Predict priority class and class probabilities for a single input vector.

        Args:
            x: 7-element float feature vector.

        Returns:
            Tuple of (class_index, class_name, dict_of_class_probabilities).
        """
        out = self.forward(x)
        probs = out["y_hat"]
        best_idx = 0
        best_prob = probs[0]
        for idx, p in enumerate(probs):
            if p > best_prob:
                best_prob = p
                best_idx = idx

        prob_dict = {
            CLASS_NAMES[i]: round(probs[i], 4) for i in range(len(CLASS_NAMES))
        }
        return best_idx, CLASS_NAMES[best_idx], prob_dict

    def save(self, file_path: Path) -> None:
        """Save MLP weights and biases to a JSON file.

        Args:
            file_path: Destination Path for model weights.

        Returns:
            None.
        """
        file_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model_type": "7-4-3-4 MultiLayerPerceptron",
            "seed": self.seed,
            "class_names": CLASS_NAMES,
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
            "W3": self.W3,
            "b3": self.b3,
            "final_loss": self.loss_history[-1] if self.loss_history else None,
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(self, file_path: Path) -> None:
        """Load MLP weights and biases from a JSON file.

        Args:
            file_path: Path to serialized JSON model file.

        Returns:
            None.

        Raises:
            ValueError: If model file is unreadable, malformed, or layer shapes do not match 7-4-3-4.
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            w1 = [[float(val) for val in row] for row in data["W1"]]
            b1 = [float(val) for val in data["b1"]]
            w2 = [[float(val) for val in row] for row in data["W2"]]
            b2 = [float(val) for val in data["b2"]]
            w3 = [[float(val) for val in row] for row in data["W3"]]
            b3 = [float(val) for val in data["b3"]]
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid MLP model file '{file_path}': {exc}") from exc

        valid_shapes = (
            len(w1) == 4
            and all(len(row) == 7 for row in w1)
            and len(b1) == 4
            and len(w2) == 3
            and all(len(row) == 4 for row in w2)
            and len(b2) == 3
            and len(w3) == 4
            and all(len(row) == 3 for row in w3)
            and len(b3) == 4
        )
        if not valid_shapes:
            raise ValueError(
                f"MLP layer shape mismatch in '{file_path}': expected 7-4-3-4 architecture."
            )

        self.seed = int(data.get("seed", 42))
        self.W1 = w1
        self.b1 = b1
        self.W2 = w2
        self.b2 = b2
        self.W3 = w3
        self.b3 = b3
