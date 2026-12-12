"""Priority predictor interface for the Smart Campus decision support pipeline.

SYNTHETIC DATA - not real university data.
CRITICAL NON-NEGOTIABLE RULE:
This module predicts priority ONLY (Urgent, High, Normal, Low).
It NEVER approves, rejects, or authorizes any request, and never replaces logic-based validation.
Exposes strictly no authorization, approval, or rejection methods.
"""

from pathlib import Path
from typing import Optional

from src.ann.config import CLASS_NAMES, MLP_CONFIG, PERCEPTRON_CONFIG
from src.ann.dataset import DATA_BANNER, load_dataset
from src.ann.mlp import MultiLayerPerceptron
from src.ann.perceptron import Perceptron
from src.common.enums import PriorityLevel
from src.common.models import FeatureVector, PriorityResult, UserRequest
from src.preprocessing.feature_builder import build_feature_vector


class PriorityPredictor:
    """Predictor service managing inference with trained Perceptron and MLP priority models."""

    def __init__(
        self,
        perceptron_model_path: Optional[Path] = None,
        mlp_model_path: Optional[Path] = None,
    ) -> None:
        """Initialize models from disk, automatically training from scratch if missing.

        Args:
            perceptron_model_path: Path to serialized Perceptron weights JSON.
            mlp_model_path: Path to serialized MLP weights JSON.

        Returns:
            None.
        """
        project_root = Path(__file__).resolve().parent.parent.parent
        models_dir = project_root / "data" / "models"
        models_dir.mkdir(parents=True, exist_ok=True)

        self.perceptron_path = perceptron_model_path or (
            models_dir / "perceptron_weights.json"
        )
        self.mlp_path = mlp_model_path or (models_dir / "mlp_weights.json")

        self.perceptron = Perceptron(n_inputs=7, seed=42)
        self.mlp = MultiLayerPerceptron(seed=42)

        self._ensure_models_loaded()

    def _ensure_models_loaded(self) -> None:
        """Load trained weights from JSON or train automatically from scratch if files are absent.

        Args:
            None.

        Returns:
            None.
        """
        needs_training = (
            not self.perceptron_path.exists() or not self.mlp_path.exists()
        )
        if needs_training:
            train_X, train_y_bin, train_y_multi, _, _, _, _, _, _ = load_dataset(
                include_val=True
            )

            # Train Perceptron
            self.perceptron.train(
                train_X,
                train_y_bin,
                epochs=PERCEPTRON_CONFIG.epochs,
                lr=PERCEPTRON_CONFIG.learning_rate,
            )
            self.perceptron.save(self.perceptron_path)

            # Train MLP (one-hot encode multi-class labels)
            train_Y_one_hot = [
                [1.0 if c == label else 0.0 for c in CLASS_NAMES]
                for label in train_y_multi
            ]
            self.mlp.train(
                train_X,
                train_Y_one_hot,
                epochs=MLP_CONFIG.epochs,
                lr=MLP_CONFIG.learning_rate,
                batch_size=MLP_CONFIG.batch_size,
            )
            self.mlp.save(self.mlp_path)
        else:
            self.perceptron.load(self.perceptron_path)
            self.mlp.load(self.mlp_path)

    def predict_priority(
        self,
        request: UserRequest,
        feature_vector: Optional[FeatureVector] = None,
        is_informational: bool = False,
    ) -> PriorityResult:
        """Predict priority class and probabilities for a request without performing authorization.

        Args:
            request: Validated UserRequest instance.
            feature_vector: Optional pre-built FeatureVector.
            is_informational: Flag marking output as advisory if request is subsequently denied.

        Returns:
            PriorityResult dataclass instance with predicted level, probabilities, and banner.
        """
        if feature_vector is None:
            feature_vector = build_feature_vector(request)

        if feature_vector is None:
            # Fallback for non-ANN requests if ever called
            return PriorityResult(
                priority_level=PriorityLevel.NORMAL,
                probabilities={"Normal": 1.0},
                binary_urgent=0,
                raw_score=0.5,
                explanation=f"[{DATA_BANNER}] Priority prediction skipped (not an Urgent or Full request).",
                is_informational=True,
            )

        features = feature_vector.to_list()

        # Run inference through both models
        bin_pred, z_sum = self.perceptron.predict(features)
        _, class_name, prob_dict = self.mlp.predict(features)

        priority_enum = PriorityLevel(class_name)
        top_prob = prob_dict[class_name]

        info_note = (
            " (Note: Informational triage only; does NOT authorize or approve request)"
            if is_informational
            else ""
        )

        explanation = (
            f"[{DATA_BANNER}] Predicted priority: {class_name} "
            f"(Confidence: {top_prob * 100:.1f}%, Binary Urgent: {bin_pred}). "
            f"Softmax outputs are class probabilities (not calibrated). "
            f"High confidence on this synthetic data reflects the deterministic labeling rule, not real-world reliability.{info_note}"
        )

        return PriorityResult(
            priority_level=priority_enum,
            probabilities=prob_dict,
            binary_urgent=bin_pred,
            raw_score=top_prob,
            explanation=explanation,
            is_informational=is_informational,
        )
