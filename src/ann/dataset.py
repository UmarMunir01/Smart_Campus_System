"""Dataset generation and loading for ANN priority classifiers.

SYNTHETIC DATA - not real university data.
Generates reproducible synthetic training and evaluation data mapped from a
plain linear urgency weighting formula for lab demonstration purposes.
"""

import csv
import hashlib
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.ann.config import (
    CLASS_NAMES,
    TEST_RATIO,
    THRESH_HIGH,
    THRESH_NORMAL,
    THRESH_URGENT,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.preprocessing.feature_builder import (
    compute_euclidean_distance,
    compute_max_pairwise_distance,
)
from src.preprocessing.validator import (
    load_valid_graph_nodes,
    load_valid_resources,
)

DATA_BANNER = "SYNTHETIC DATA - not real university data"


def compute_dataset_config_hash(n_samples: int = 600, seed: int = 42) -> str:
    """Compute a deterministic hash of all dataset generation parameters from config.py.

    Args:
        n_samples: Number of samples generated.
        seed: Random seed for dataset synthesis and splitting.

    Returns:
        16-character hexadecimal SHA-256 digest string.
    """
    payload = (
        f"n={n_samples}|seed={seed}|"
        f"thresh={THRESH_URGENT},{THRESH_HIGH},{THRESH_NORMAL}|"
        f"split={TRAIN_RATIO},{VAL_RATIO},{TEST_RATIO}|"
        f"classes={','.join(CLASS_NAMES)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def calculate_synthetic_urgency_score(
    severity_norm: float,
    time_sensitivity_norm: float,
    crowd_norm: float,
    distance_norm: float,
    hint: float,
    role_code: float,
) -> float:
    """Compute plain weighted urgency score with no engineered non-linear or interaction terms.

    Formula:
        urgency_score = 0.40*severity + 0.30*time_sensitivity + 0.10*crowd
                        + 0.10*(1 - distance) + 0.05*hint + 0.05*role_code

    Args:
        severity_norm: Normalized severity in range [0.0, 1.0].
        time_sensitivity_norm: Normalized time sensitivity in range [0.0, 1.0].
        crowd_norm: Normalized crowd level in range [0.0, 1.0].
        distance_norm: Normalized distance in range [0.0, 1.0].
        hint: Eligibility hint value (0.0 or 1.0).
        role_code: Encoded user role (0.0 for student, 0.5 for instructor, 1.0 for staff).

    Returns:
        Computed urgency score strictly bounded within [0.0, 1.0].
    """
    score = (
        0.40 * severity_norm
        + 0.30 * time_sensitivity_norm
        + 0.10 * crowd_norm
        + 0.10 * (1.0 - distance_norm)
        + 0.05 * hint
        + 0.05 * role_code
    )
    return min(max(score, 0.0), 1.0)


def score_to_multiclass_label(score: float) -> str:
    """Map a continuous urgency score to one of 4 priority classes using frozen thresholds.

    Args:
        score: Continuous urgency score in range [0.0, 1.0].

    Returns:
        Class name string: 'Urgent', 'High', 'Normal', or 'Low'.
    """
    if score >= THRESH_URGENT:
        return "Urgent"
    elif score >= THRESH_HIGH:
        return "High"
    elif score >= THRESH_NORMAL:
        return "Normal"
    else:
        return "Low"


def generate_synthetic_dataset(
    n_samples: int = 600,
    seed: int = 42,
    output_csv_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Generate reproducible synthetic samples and write to ann_dataset.csv with train/val/test splits.

    Args:
        n_samples: Number of synthetic request records to synthesize (default 600).
        seed: Random seed for exact reproducibility (default 42).
        output_csv_path: Optional target CSV file path.

    Returns:
        List of sample dictionaries containing features, labels, and train/val/test split.
    """
    rng = random.Random(seed)
    nodes = load_valid_graph_nodes()
    resources = load_valid_resources()
    max_d = compute_max_pairwise_distance(nodes)

    node_names = sorted(list(nodes.keys()))
    resource_keys = sorted(list(resources.keys()))

    roles = [0.0, 0.5, 1.0]  # student, instructor, staff
    request_types = [0.75, 1.0]  # Urgent_Service_Request, Full_Service_Request
    hints = [0.0, 1.0]

    raw_samples: List[Dict[str, Any]] = []

    for idx in range(n_samples):
        role_val = rng.choice(roles)
        req_type_val = rng.choice(request_types)
        sev_int = rng.randint(1, 5)
        ts_int = rng.randint(1, 5)
        crowd_int = rng.randint(1, 5)

        sev_norm = (sev_int - 1) / 4.0
        ts_norm = (ts_int - 1) / 4.0
        crowd_norm = (crowd_int - 1) / 4.0

        orig_node = rng.choice(node_names)
        if req_type_val == 0.75:  # Urgent
            dest_node = rng.choice(node_names)
            dest_coord = (nodes[dest_node]["x"], nodes[dest_node]["y"])
        else:  # Full
            res_key = rng.choice(resource_keys)
            home_loc = resources[res_key]["home_location"]
            dest_coord = (nodes[home_loc]["x"], nodes[home_loc]["y"])

        orig_coord = (nodes[orig_node]["x"], nodes[orig_node]["y"])
        dist = compute_euclidean_distance(orig_coord, dest_coord)
        dist_norm = dist / max_d if max_d > 0 else 0.0

        hint_val = rng.choice(hints)

        score = calculate_synthetic_urgency_score(
            severity_norm=sev_norm,
            time_sensitivity_norm=ts_norm,
            crowd_norm=crowd_norm,
            distance_norm=dist_norm,
            hint=hint_val,
            role_code=role_val,
        )

        label = score_to_multiclass_label(score)
        binary_label = 1 if label == "Urgent" else 0

        raw_samples.append({
            "sample_id": idx + 1,
            "x1_role": role_val,
            "x2_req_type": req_type_val,
            "x3_severity": sev_norm,
            "x4_time_sensitivity": ts_norm,
            "x5_crowd": crowd_norm,
            "x6_distance": round(dist_norm, 4),
            "x7_hint": hint_val,
            "urgency_score": round(score, 4),
            "class_label": label,
            "binary_label": binary_label,
        })

    # Stratified 70/10/20 train/val/test split per class
    by_class: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CLASS_NAMES}
    for s in raw_samples:
        by_class[s["class_label"]].append(s)

    for c in CLASS_NAMES:
        rng.shuffle(by_class[c])
        total_c = len(by_class[c])
        train_idx = int(round(total_c * TRAIN_RATIO, 6))
        val_idx = int(round(total_c * (TRAIN_RATIO + VAL_RATIO), 6))
        for i, s in enumerate(by_class[c]):
            if i < train_idx:
                s["split"] = "train"
            elif i < val_idx:
                s["split"] = "val"
            else:
                s["split"] = "test"

    # Sort back by sample_id
    raw_samples.sort(key=lambda s: s["sample_id"])

    # Determine default CSV output path
    if output_csv_path is None:
        output_csv_path = (
            Path(__file__).resolve().parent.parent.parent
            / "data"
            / "ann_dataset.csv"
        )
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    config_hash = compute_dataset_config_hash(n_samples=n_samples, seed=seed)

    with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
        f.write(f"# {DATA_BANNER}\n")
        f.write(f"# CONFIG_HASH: {config_hash}\n")
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "x1_role",
                "x2_req_type",
                "x3_severity",
                "x4_time_sensitivity",
                "x5_crowd",
                "x6_distance",
                "x7_hint",
                "urgency_score",
                "class_label",
                "binary_label",
                "split",
            ],
        )
        writer.writeheader()
        for sample in raw_samples:
            writer.writerow(sample)

    return raw_samples


def load_dataset(
    csv_path: Optional[Path] = None,
    include_val: bool = False,
) -> Any:
    """Load train, val, and test splits from the dataset CSV.

    Args:
        csv_path: Optional path to ann_dataset.csv.
        include_val: If True, returns (train, val, test) 9-tuple. If False, returns (train, test) 6-tuple.

    Returns:
        Tuple of dataset splits (either 6-tuple or 9-tuple).
    """
    if csv_path is None:
        csv_path = (
            Path(__file__).resolve().parent.parent.parent
            / "data"
            / "ann_dataset.csv"
        )

    expected_hash = compute_dataset_config_hash()
    needs_regen = not csv_path.exists()

    if not needs_regen:
        found_hash = None
        with open(csv_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.startswith("#"):
                    break
                if line.startswith("# CONFIG_HASH:"):
                    found_hash = line.split(":", 1)[1].strip()
                    break
        if found_hash != expected_hash:
            needs_regen = True

    if needs_regen:
        generate_synthetic_dataset(output_csv_path=csv_path)

    train_X: List[List[float]] = []
    train_y_bin: List[int] = []
    train_y_multi: List[str] = []

    val_X: List[List[float]] = []
    val_y_bin: List[int] = []
    val_y_multi: List[str] = []

    test_X: List[List[float]] = []
    test_y_bin: List[int] = []
    test_y_multi: List[str] = []

    with open(csv_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if not line.startswith("#")]

    reader = csv.DictReader(lines)
    for row in reader:
        features = [
            float(row["x1_role"]),
            float(row["x2_req_type"]),
            float(row["x3_severity"]),
            float(row["x4_time_sensitivity"]),
            float(row["x5_crowd"]),
            float(row["x6_distance"]),
            float(row["x7_hint"]),
        ]
        bin_label = int(row["binary_label"])
        multi_label = row["class_label"]
        split = row["split"]

        if split == "train":
            train_X.append(features)
            train_y_bin.append(bin_label)
            train_y_multi.append(multi_label)
        elif split == "val":
            val_X.append(features)
            val_y_bin.append(bin_label)
            val_y_multi.append(multi_label)
        else:
            test_X.append(features)
            test_y_bin.append(bin_label)
            test_y_multi.append(multi_label)

    if include_val:
        return (
            train_X,
            train_y_bin,
            train_y_multi,
            val_X,
            val_y_bin,
            val_y_multi,
            test_X,
            test_y_bin,
            test_y_multi,
        )

    # When include_val=False, combine train + val so train has the complete training partition (80%)
    full_train_X = train_X + val_X
    full_train_y_bin = train_y_bin + val_y_bin
    full_train_y_multi = train_y_multi + val_y_multi

    return (
        full_train_X,
        full_train_y_bin,
        full_train_y_multi,
        test_X,
        test_y_bin,
        test_y_multi,
    )
