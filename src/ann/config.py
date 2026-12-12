"""Configuration module for ANN hyperparameters and frozen classification thresholds.

SYNTHETIC DATA - not real university data.
Records all fixed hyperparameters, frozen decision boundaries, and dataset split ratios.
"""

from dataclasses import dataclass
import math
from typing import Any, List, Sequence


# --- FROZEN CLASSIFICATION THRESHOLDS ---
# Chosen once before model training to guarantee balanced class distribution
THRESH_URGENT: float = 0.65
THRESH_HIGH: float = 0.48
THRESH_NORMAL: float = 0.32

CLASS_NAMES: List[str] = ["Urgent", "High", "Normal", "Low"]

# --- DATASET SPLIT RATIOS ---
# The test set is held out strictly for final reporting.
# Any validation or hyperparameter tuning uses only the validation split carved from training data.
TRAIN_RATIO: float = 0.70  # 70% of total (carved from training portion)
VAL_RATIO: float = 0.10    # 10% of total (validation split for tuning/monitoring)
TEST_RATIO: float = 0.20   # 20% of total (held out strictly for final evaluation report)

# --- MODEL HYPERPARAMETERS ---
@dataclass(frozen=True)
class PerceptronConfig:
    """Hyperparameters for the single-layer binary Perceptron."""

    n_inputs: int = 7
    learning_rate: float = 0.05
    epochs: int = 50
    seed: int = 42


@dataclass(frozen=True)
class MLPConfig:
    """Hyperparameters for the 7-4-3-4 Multi-Layer Perceptron."""

    n_inputs: int = 7
    hidden_dim_1: int = 4  # Hidden Layer 1 neurons (bias_h1)
    hidden_dim_2: int = 3  # Hidden Layer 2 neurons (bias_h2)
    output_dim: int = 4    # Output Layer neurons (bias_out)
    learning_rate: float = 0.08
    epochs: int = 150
    batch_size: int = 16
    seed: int = 42


# Global configuration instances
PERCEPTRON_CONFIG = PerceptronConfig()
MLP_CONFIG = MLPConfig()


def validate_numeric_feature_vector(x: Any, expected_len: int) -> List[float]:
    """Validate that an ANN input feature vector has exact length and finite numeric values.

    Args:
        x: Input sequence of numeric features.
        expected_len: Required number of input features.

    Returns:
        Validated list of floats of length expected_len.

    Raises:
        ValueError: If x is not a sequence of expected_len finite numbers.
    """
    if isinstance(x, (str, bytes)) or not isinstance(x, Sequence):
        raise ValueError(
            f"Feature vector must be a numeric sequence of length {expected_len}, got {type(x).__name__}."
        )
    if len(x) != expected_len:
        raise ValueError(
            f"Expected {expected_len} input features, got {len(x)}."
        )
    cleaned: List[float] = []
    for idx, val in enumerate(x):
        if isinstance(val, bool):
            raise ValueError(
                f"Feature at index {idx} must be numeric, got boolean."
            )
        try:
            num = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Feature at index {idx} must be numeric, got '{val}'."
            ) from exc
        if not math.isfinite(num):
            raise ValueError(f"Feature at index {idx} must be finite, got {num}.")
        cleaned.append(num)
    return cleaned
