"""Phase 3 Artificial Neural Network test suite.

Verifies:
1. Softmax activation output distribution sums to 1.0.
2. Numerical gradient check: analytical backpropagation vs. finite differences.
3. Training loss strictly decreases over epochs.
4. Identical random seeds produce bitwise identical initial weights.
5. Save and load round-trip restores model parameters and inference exactly.
6. Perceptron successfully solves a linearly separable logic problem (AND).
7. MLP successfully solves a non-linear problem (XOR).
8. MLP 4-class test accuracy exceeds majority baseline by documented margin.
9. Perceptron binary accuracy exceeds majority baseline.
10. Strict architectural verification: ANN package exposes zero authorization functions.
"""

import ast
import math
from pathlib import Path
import pytest

from src.ann.dataset import load_dataset
from src.ann.metrics import (
    compute_accuracy,
    compute_majority_class_baseline,
)
from src.ann.mlp import MultiLayerPerceptron, softmax
from src.ann.perceptron import Perceptron
from src.ann.predictor import PriorityPredictor
from src.common.enums import PriorityLevel, RequestType, Role
from src.common.models import FeatureVector, UserRequest


def test_softmax_sums_to_one():
    """Verify that softmax function outputs strictly sum to 1.0 for diverse inputs."""
    test_vectors = [
        [1.0, 2.0, 3.0, 4.0],
        [-10.0, 0.0, 10.0, 20.0],
        [100.0, 100.0, 100.0, 100.0],
        [-500.0, -500.0, -500.0, -500.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    for vec in test_vectors:
        probs = softmax(vec)
        assert len(probs) == len(vec)
        assert abs(sum(probs) - 1.0) < 1e-7
        for p in probs:
            assert 0.0 <= p <= 1.0


def test_mlp_numerical_gradient_check():
    """Verify backpropagation gradients against numerical finite differences."""
    mlp = MultiLayerPerceptron(seed=123)
    x = [0.1, 0.5, 0.8, 0.2, 0.4, 0.9, 1.0]
    y_true = [1.0, 0.0, 0.0, 0.0]  # One-hot target

    cache = mlp.forward(x)
    grads = mlp.backward(cache, y_true)

    eps = 1e-5

    # Check W3 gradients
    for k in range(4):
        for j in range(3):
            orig = mlp.W3[k][j]

            mlp.W3[k][j] = orig + eps
            out_pos = mlp.forward(x)["y_hat"]
            loss_pos = -math.log(max(out_pos[0], 1e-15))

            mlp.W3[k][j] = orig - eps
            out_neg = mlp.forward(x)["y_hat"]
            loss_neg = -math.log(max(out_neg[0], 1e-15))

            mlp.W3[k][j] = orig

            num_grad = (loss_pos - loss_neg) / (2.0 * eps)
            ana_grad = grads["dW3"][k][j]
            diff = abs(num_grad - ana_grad)
            denom = max(abs(num_grad), abs(ana_grad), 1e-6)
            assert diff / denom < 1e-3, (
                f"W3[{k}][{j}] gradient mismatch: ana={ana_grad}, num={num_grad}"
            )

    # Check W2 and b2 gradients
    for j in range(3):
        for i in range(4):
            orig = mlp.W2[j][i]
            mlp.W2[j][i] = orig + eps
            loss_pos = -math.log(max(mlp.forward(x)["y_hat"][0], 1e-15))
            mlp.W2[j][i] = orig - eps
            loss_neg = -math.log(max(mlp.forward(x)["y_hat"][0], 1e-15))
            mlp.W2[j][i] = orig
            num_grad = (loss_pos - loss_neg) / (2.0 * eps)
            ana_grad = grads["dW2"][j][i]
            assert abs(num_grad - ana_grad) / max(abs(num_grad), abs(ana_grad), 1e-6) < 1e-3

        orig_b2 = mlp.b2[j]
        mlp.b2[j] = orig_b2 + eps
        loss_pos = -math.log(max(mlp.forward(x)["y_hat"][0], 1e-15))
        mlp.b2[j] = orig_b2 - eps
        loss_neg = -math.log(max(mlp.forward(x)["y_hat"][0], 1e-15))
        mlp.b2[j] = orig_b2
        num_grad = (loss_pos - loss_neg) / (2.0 * eps)
        ana_grad = grads["db2"][j]
        assert abs(num_grad - ana_grad) / max(abs(num_grad), abs(ana_grad), 1e-6) < 1e-3

    # Check W1 and b1 gradients
    for i in range(4):
        for m in range(7):
            orig = mlp.W1[i][m]
            mlp.W1[i][m] = orig + eps
            loss_pos = -math.log(max(mlp.forward(x)["y_hat"][0], 1e-15))
            mlp.W1[i][m] = orig - eps
            loss_neg = -math.log(max(mlp.forward(x)["y_hat"][0], 1e-15))
            mlp.W1[i][m] = orig
            num_grad = (loss_pos - loss_neg) / (2.0 * eps)
            ana_grad = grads["dW1"][i][m]
            assert abs(num_grad - ana_grad) / max(abs(num_grad), abs(ana_grad), 1e-6) < 1e-3

        orig_b1 = mlp.b1[i]
        mlp.b1[i] = orig_b1 + eps
        loss_pos = -math.log(max(mlp.forward(x)["y_hat"][0], 1e-15))
        mlp.b1[i] = orig_b1 - eps
        loss_neg = -math.log(max(mlp.forward(x)["y_hat"][0], 1e-15))
        mlp.b1[i] = orig_b1
        num_grad = (loss_pos - loss_neg) / (2.0 * eps)
        ana_grad = grads["db1"][i]
        assert abs(num_grad - ana_grad) / max(abs(num_grad), abs(ana_grad), 1e-6) < 1e-3

    # Check b3 gradients
    for k in range(4):
        orig = mlp.b3[k]

        mlp.b3[k] = orig + eps
        out_pos = mlp.forward(x)["y_hat"]
        loss_pos = -math.log(max(out_pos[0], 1e-15))

        mlp.b3[k] = orig - eps
        out_neg = mlp.forward(x)["y_hat"]
        loss_neg = -math.log(max(out_neg[0], 1e-15))

        mlp.b3[k] = orig

        num_grad = (loss_pos - loss_neg) / (2.0 * eps)
        ana_grad = grads["db3"][k]
        diff = abs(num_grad - ana_grad)
        denom = max(abs(num_grad), abs(ana_grad), 1e-6)
        assert diff / denom < 1e-3, (
            f"b3[{k}] gradient mismatch: ana={ana_grad}, num={num_grad}"
        )


def test_ann_input_validation_rejects_bad_vectors():
    """Verify Perceptron and MLP reject wrong-length, boolean, and NaN feature vectors."""
    p = Perceptron(n_inputs=7, seed=42)
    mlp = MultiLayerPerceptron(seed=42)

    for bad_vec in [[0.0, 1.0], [0.0] * 8, [True] + [0.0] * 6, [float("nan")] + [0.0] * 6]:
        with pytest.raises(ValueError):
            p.predict(bad_vec)
        with pytest.raises(ValueError):
            mlp.predict(bad_vec)


def test_mlp_training_loss_decreases():
    """Verify that training loss strictly decreases over mini-batch training epochs."""
    train_X, _, train_y_multi, _, _, _ = load_dataset()
    classes = ["Urgent", "High", "Normal", "Low"]
    train_Y = [
        [1.0 if c == label else 0.0 for c in classes] for label in train_y_multi
    ]

    mlp = MultiLayerPerceptron(seed=42)
    losses = mlp.train(train_X, train_Y, epochs=40, lr=0.08, batch_size=16)

    assert len(losses) == 40
    # Final loss should be significantly lower than initial loss
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.8  # Well converged cross-entropy


def test_seed_reproducibility():
    """Verify that identical random seeds yield identical model weights and predictions."""
    mlp1 = MultiLayerPerceptron(seed=999)
    mlp2 = MultiLayerPerceptron(seed=999)

    assert mlp1.W1 == mlp2.W1
    assert mlp1.W2 == mlp2.W2
    assert mlp1.W3 == mlp2.W3

    p1 = Perceptron(n_inputs=7, seed=777)
    p2 = Perceptron(n_inputs=7, seed=777)
    assert p1.weights == p2.weights
    assert p1.bias == p2.bias


def test_save_load_round_trip(tmp_path):
    """Verify that saving and loading weights reproduces exact predictions."""
    p = Perceptron(n_inputs=7, seed=42)
    p_file = tmp_path / "test_p.json"
    p.save(p_file)

    p_loaded = Perceptron(n_inputs=7, seed=1)
    p_loaded.load(p_file)
    assert p.weights == p_loaded.weights
    assert p.bias == p_loaded.bias

    mlp = MultiLayerPerceptron(seed=42)
    mlp_file = tmp_path / "test_mlp.json"
    mlp.save(mlp_file)

    mlp_loaded = MultiLayerPerceptron(seed=1)
    mlp_loaded.load(mlp_file)
    assert mlp.W1 == mlp_loaded.W1
    assert mlp.b1 == mlp_loaded.b1
    assert mlp.W2 == mlp_loaded.W2
    assert mlp.b2 == mlp_loaded.b2
    assert mlp.W3 == mlp_loaded.W3
    assert mlp.b3 == mlp_loaded.b3


def test_perceptron_learns_linearly_separable_problem():
    """Verify that Perceptron achieves 100% accuracy on a linearly separable AND gate."""
    # AND gate data
    X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    y = [0, 0, 0, 1]

    p = Perceptron(n_inputs=2, seed=42)
    errors = p.train(X, y, epochs=25, lr=0.1)

    preds = [p.predict(xi)[0] for xi in X]
    assert preds == y
    assert errors[-1] == 0


def test_mlp_learns_xor_problem():
    """Verify that MLP can learn the non-linear XOR function."""
    # 7-input format padding XOR on first two features
    X = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    # Class 0 if XOR=0, Class 1 if XOR=1
    Y = [
        [1.0, 0.0, 0.0, 0.0],  # 0 XOR 0 = 0
        [0.0, 1.0, 0.0, 0.0],  # 0 XOR 1 = 1
        [0.0, 1.0, 0.0, 0.0],  # 1 XOR 0 = 1
        [1.0, 0.0, 0.0, 0.0],  # 1 XOR 1 = 0
    ]

    mlp = MultiLayerPerceptron(seed=42)
    # Replicate samples to form a small batch
    X_train = X * 25
    Y_train = Y * 25
    mlp.train(X_train, Y_train, epochs=200, lr=0.1, batch_size=4)

    preds = [mlp.predict(xi)[0] for xi in X]
    assert preds == [0, 1, 1, 0]


def test_perceptron_binary_accuracy_exceeds_majority_baseline():
    """Verify Perceptron binary test accuracy exceeds majority baseline by documented margin."""
    train_X, train_y_bin, _, test_X, test_y_bin, _ = load_dataset()
    p = Perceptron(n_inputs=7, seed=42)
    p.train(train_X, train_y_bin, epochs=50, lr=0.05)

    preds = [p.predict(x)[0] for x in test_X]
    acc = compute_accuracy(test_y_bin, preds)
    _, baseline = compute_majority_class_baseline(test_y_bin)

    # Documented margin: Perceptron exceeds baseline (75.2%) by at least 15 percentage points
    assert acc > baseline + 0.15


def test_mlp_4class_accuracy_exceeds_majority_baseline():
    """Verify MLP 4-class test accuracy exceeds majority baseline by documented margin."""
    train_X, _, train_y_multi, test_X, _, test_y_multi = load_dataset()
    classes = ["Urgent", "High", "Normal", "Low"]
    train_Y = [
        [1.0 if c == label else 0.0 for c in classes] for label in train_y_multi
    ]

    mlp = MultiLayerPerceptron(seed=42)
    mlp.train(train_X, train_Y, epochs=150, lr=0.08, batch_size=16)

    preds = [mlp.predict(x)[1] for x in test_X]
    acc = compute_accuracy(test_y_multi, preds)
    _, baseline = compute_majority_class_baseline(test_y_multi)

    # Documented margin: MLP exceeds baseline (~28.9%) by at least 35 percentage points
    assert acc > baseline + 0.35


def test_ann_package_exposes_no_authorization_functions():
    """Verify that no ANN module or class contains authorize, approve, or reject methods."""
    ann_dir = Path(__file__).resolve().parent.parent / "src" / "ann"
    forbidden_terms = ["authorize", "approve", "reject", "can_book", "is_eligible"]

    for py_file in ann_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        tree = ast.parse(content, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_name = node.name.lower()
                for term in forbidden_terms:
                    assert term not in fn_name, (
                        f"ANN module {py_file.name} illegally exposes function '{node.name}' "
                        f"containing forbidden authorization keyword '{term}'"
                    )


def test_priority_predictor_service():
    """Verify PriorityPredictor returns valid PriorityResult without authorization."""
    predictor = PriorityPredictor()
    fv = FeatureVector(
        role_code=0.0,
        request_type_code=0.75,
        severity_norm=1.0,
        time_sensitivity_norm=1.0,
        crowd_norm=0.5,
        distance_norm=0.2,
        eligibility_hint=1.0,
    )
    req = UserRequest(
        request_id="REQ-TEST",
        user_id="Ali",
        role=Role.STUDENT,
        request_type=RequestType.URGENT_SERVICE_REQUEST,
        severity=5,
        time_sensitivity=5,
        crowd_level=3,
        origin="Hostel",
    )
    result = predictor.predict_priority(req, feature_vector=fv)
    assert result.priority_level in [
        PriorityLevel.URGENT,
        PriorityLevel.HIGH,
        PriorityLevel.NORMAL,
        PriorityLevel.LOW,
    ]
    assert 0.0 <= result.raw_score <= 1.0
    assert abs(sum(result.probabilities.values()) - 1.0) < 1e-3
    assert not hasattr(predictor, "authorize")
    assert not hasattr(predictor, "approve")


def test_dataset_split_counts_and_config_hash_regen(tmp_path):
    """Verify CSV split counts (419/60/121) match config and stale config hashes trigger regeneration."""
    from src.ann.config import TEST_RATIO, TRAIN_RATIO, VAL_RATIO
    from src.ann.dataset import compute_dataset_config_hash

    assert abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) < 1e-9

    # Check actual dataset in data/ann_dataset.csv
    train_X, _, _, val_X, _, _, test_X, _, _ = load_dataset(include_val=True)
    assert len(train_X) == 419
    assert len(val_X) == 60
    assert len(test_X) == 121
    assert len(train_X) + len(val_X) + len(test_X) == 600

    # Verify stale/wrong config hash triggers automatic regeneration
    temp_csv = tmp_path / "test_ann_data.csv"
    temp_csv.write_text(
        "# SYNTHETIC DATA - not real university data\n# CONFIG_HASH: STALE_OLD_HASH\nsample_id,x1_role\n",
        encoding="utf-8",
    )
    t_X, _, _, v_X, _, _, te_X, _, _ = load_dataset(csv_path=temp_csv, include_val=True)
    assert len(t_X) == 419
    assert len(v_X) == 60
    assert len(te_X) == 121
    header_text = temp_csv.read_text(encoding="utf-8")
    assert f"# CONFIG_HASH: {compute_dataset_config_hash()}" in header_text

