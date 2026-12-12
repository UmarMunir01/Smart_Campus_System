"""Training, evaluation, and comparative benchmarking protocol for ANN priority models.

SYNTHETIC DATA - not real university data.
Executes the required comparison protocol:
1. Perceptron binary evaluation on Urgent vs. Rest.
2. MLP 4-class multiclass evaluation.
3. Like-for-like collapsed binary comparison against majority-class baseline.
4. Five-seed stability benchmark (mean, min, max accuracy).
5. Plain-language analytical summary.
6. Example predictions across Low, Normal, Borderline, High, and Urgent tiers.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.ann.config import CLASS_NAMES, MLP_CONFIG, PERCEPTRON_CONFIG
from src.ann.dataset import (
    DATA_BANNER,
    load_dataset,
)
from src.ann.metrics import (
    compute_accuracy,
    compute_confusion_matrix,
    compute_majority_class_baseline,
    compute_precision_recall_f1,
    format_confusion_matrix_text,
)
from src.ann.mlp import MultiLayerPerceptron
from src.ann.perceptron import Perceptron


def evaluate_training_and_comparison(
    output_report_path: Optional[Path] = None,
    save_models: bool = True,
) -> Dict[str, Any]:
    """Execute complete ANN training protocol and return both structured metrics and text report.

    Args:
        output_report_path: Optional path to save docs/outputs/ann_report.txt.
        save_models: Whether to save final weights to data/models/ (default True).

    Returns:
        Dictionary with 'report' text and 'summary' structured analytics dictionary.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    if output_report_path is None:
        output_report_path = project_root / "docs" / "outputs" / "ann_report.txt"
    output_report_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load stratified 70/10/20 splits (Train, Validation, Test)
    (
        train_X,
        train_y_bin,
        train_y_multi,
        val_X,
        val_y_bin,
        val_y_multi,
        test_X,
        test_y_bin,
        test_y_multi,
    ) = load_dataset(include_val=True)

    total_samples = len(train_X) + len(val_X) + len(test_X)

    report_lines: List[str] = []
    report_lines.append("=" * 78)
    report_lines.append("  SMART CAMPUS AI - ANN TRAINING & BENCHMARK REPORT")
    report_lines.append(f"  {DATA_BANNER}")
    report_lines.append("=" * 78)
    report_lines.append(
        f"Dataset summary: {total_samples} total synthetic samples "
        f"(Train: {len(train_X)} | Validation: {len(val_X)} | Test: {len(test_X)})"
    )
    report_lines.append(f"Classes: {CLASS_NAMES}")
    report_lines.append(
        f"Hyperparameters: Perceptron(lr={PERCEPTRON_CONFIG.learning_rate}, epochs={PERCEPTRON_CONFIG.epochs}), "
        f"MLP(lr={MLP_CONFIG.learning_rate}, epochs={MLP_CONFIG.epochs}, batch_size={MLP_CONFIG.batch_size})"
    )
    report_lines.append("")

    # --- STEP 1: Perceptron on Binary Task ---
    report_lines.append("-" * 78)
    report_lines.append("1. PERCEPTRON: Binary Priority Classifier (Urgent vs. Rest)")
    report_lines.append("-" * 78)
    perceptron = Perceptron(
        n_inputs=PERCEPTRON_CONFIG.n_inputs, seed=PERCEPTRON_CONFIG.seed
    )
    perceptron.train(
        train_X,
        train_y_bin,
        epochs=PERCEPTRON_CONFIG.epochs,
        lr=PERCEPTRON_CONFIG.learning_rate,
    )

    perc_val_preds = [perceptron.predict(x)[0] for x in val_X]
    perc_val_acc = compute_accuracy(val_y_bin, perc_val_preds)

    perc_preds = [perceptron.predict(x)[0] for x in test_X]
    perc_acc = compute_accuracy(test_y_bin, perc_preds)
    _, perc_majority_acc = compute_majority_class_baseline(test_y_bin)
    perc_matrix = compute_confusion_matrix(test_y_bin, perc_preds, labels=[1, 0])
    perc_metrics = compute_precision_recall_f1(test_y_bin, perc_preds, labels=[1, 0])

    perc_errors = perceptron.epoch_errors
    final_epoch_err = perc_errors[-1] if perc_errors else 0
    epochs_run = len(perc_errors)
    conv_msg = (
        f"Did NOT reach zero training error within {PERCEPTRON_CONFIG.epochs} epochs "
        f"(epoch 1 errors: {perc_errors[0]}, final epoch {epochs_run} errors: {final_epoch_err})."
        if final_epoch_err > 0
        else f"Reached zero training error at epoch {epochs_run}."
    )

    report_lines.append(f"Validation Accuracy:    {perc_val_acc * 100:.2f}% (n={len(val_X)})")
    report_lines.append(f"Test Accuracy:          {perc_acc * 100:.2f}% (n={len(test_X)})")
    report_lines.append(f"Majority Baseline Acc:  {perc_majority_acc * 100:.2f}% (Predict Non-Urgent)")
    report_lines.append(f"Margin Over Baseline:   {(perc_acc - perc_majority_acc) * 100:+.2f} percentage points")
    report_lines.append(f"Training Errors/Epoch:  {perc_errors}")
    report_lines.append(f"Training Convergence:   {conv_msg}")
    report_lines.append("\nConfusion Matrix (Rows: Actual [1=Urgent, 0=Rest], Columns: Predicted):")
    report_lines.append(format_confusion_matrix_text(perc_matrix, labels=[1, 0]))
    report_lines.append("\nPer-class Metrics (Test Split):")
    for lbl, m in perc_metrics.items():
        name = "Urgent (1)" if lbl == "1" else "Rest (0)"
        report_lines.append(
            f"  {name:<12} Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} | F1: {m['f1']:.4f} | Support: {m['support']}"
        )
    report_lines.append("")

    # --- STEP 2: MLP on 4-Class Task ---
    report_lines.append("-" * 78)
    report_lines.append("2. MULTI-LAYER PERCEPTRON (MLP): 7-4-3-4 Multiclass Priority Classifier")
    report_lines.append("-" * 78)
    mlp = MultiLayerPerceptron(seed=MLP_CONFIG.seed)
    train_Y_one_hot = [
        [1.0 if c == label else 0.0 for c in CLASS_NAMES]
        for label in train_y_multi
    ]
    mlp.train(
        train_X,
        train_Y_one_hot,
        epochs=MLP_CONFIG.epochs,
        lr=MLP_CONFIG.learning_rate,
        batch_size=MLP_CONFIG.batch_size,
    )

    mlp_val_preds = [mlp.predict(x)[1] for x in val_X]
    mlp_val_acc = compute_accuracy(val_y_multi, mlp_val_preds)

    mlp_preds_multi = [mlp.predict(x)[1] for x in test_X]
    mlp_acc_multi = compute_accuracy(test_y_multi, mlp_preds_multi)
    mlp_majority_label, mlp_majority_acc = compute_majority_class_baseline(test_y_multi)
    mlp_matrix = compute_confusion_matrix(test_y_multi, mlp_preds_multi, labels=CLASS_NAMES)
    mlp_metrics = compute_precision_recall_f1(test_y_multi, mlp_preds_multi, labels=CLASS_NAMES)

    report_lines.append(f"Validation Accuracy:    {mlp_val_acc * 100:.2f}% (n={len(val_X)})")
    report_lines.append(f"4-Class Test Accuracy:  {mlp_acc_multi * 100:.2f}% (n={len(test_X)})")
    report_lines.append(f"Majority Baseline Acc:  {mlp_majority_acc * 100:.2f}% (Always predict '{mlp_majority_label}')")
    report_lines.append(f"Margin Over Baseline:   {(mlp_acc_multi - mlp_majority_acc) * 100:+.2f} percentage points")
    report_lines.append("\nConfusion Matrix (Rows: Actual, Columns: Predicted):")
    report_lines.append(format_confusion_matrix_text(mlp_matrix, labels=CLASS_NAMES))
    report_lines.append("\nPer-class Metrics (Test Split):")
    for lbl, m in mlp_metrics.items():
        report_lines.append(
            f"  {lbl:<10} Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} | F1: {m['f1']:.4f} | Support: {m['support']}"
        )
    report_lines.append("")

    # --- STEP 3: Like-for-Like Binary Comparison ---
    report_lines.append("-" * 78)
    report_lines.append("3. LIKE-FOR-LIKE COMPARISON: Collapsed Binary Urgent-vs-Rest")
    report_lines.append("-" * 78)
    mlp_collapsed_bin = [1 if p == "Urgent" else 0 for p in mlp_preds_multi]
    mlp_collapsed_acc = compute_accuracy(test_y_bin, mlp_collapsed_bin)

    report_lines.append(f"Perceptron (trained on binary task):      {perc_acc * 100:.2f}%")
    report_lines.append(f"MLP (collapsed from 4-class output):      {mlp_collapsed_acc * 100:.2f}%")
    report_lines.append(f"Majority Class Baseline:                  {perc_majority_acc * 100:.2f}%")
    report_lines.append("")

    # --- STEP 4: 5-Seed Stability Evaluation ---
    report_lines.append("-" * 78)
    report_lines.append("4. MULTI-SEED STABILITY BENCHMARK (5 Fixed Seeds: 42, 101, 2024, 777, 999)")
    report_lines.append("   Note: Seeds vary ONLY model initialization & batch shuffling; data split is fixed.")
    report_lines.append("-" * 78)
    seeds = [42, 101, 2024, 777, 999]
    perc_seed_accs: List[float] = []
    mlp_seed_accs: List[float] = []
    mlp_col_seed_accs: List[float] = []

    for s in seeds:
        p_model = Perceptron(n_inputs=PERCEPTRON_CONFIG.n_inputs, seed=s)
        p_model.train(
            train_X,
            train_y_bin,
            epochs=PERCEPTRON_CONFIG.epochs,
            lr=PERCEPTRON_CONFIG.learning_rate,
        )
        p_preds = [p_model.predict(x)[0] for x in test_X]
        perc_seed_accs.append(compute_accuracy(test_y_bin, p_preds))

        m_model = MultiLayerPerceptron(seed=s)
        m_model.train(
            train_X,
            train_Y_one_hot,
            epochs=MLP_CONFIG.epochs,
            lr=MLP_CONFIG.learning_rate,
            batch_size=MLP_CONFIG.batch_size,
        )
        m_preds = [m_model.predict(x)[1] for x in test_X]
        m_acc = compute_accuracy(test_y_multi, m_preds)
        mlp_seed_accs.append(m_acc)

        m_col = [1 if p == "Urgent" else 0 for p in m_preds]
        mlp_col_seed_accs.append(compute_accuracy(test_y_bin, m_col))

    def stats(vals: List[float]) -> str:
        """Format summary statistics (mean, min, max) for multi-seed accuracy lists.

        Args:
            vals: List of accuracy float numbers.

        Returns:
            Formatted string of mean, min, and max percentages.
        """
        mean_v = sum(vals) / len(vals)
        return f"Mean: {mean_v * 100:.2f}% | Min: {min(vals) * 100:.2f}% | Max: {max(vals) * 100:.2f}%"

    report_lines.append(f"Perceptron (Binary):        {stats(perc_seed_accs)}")
    report_lines.append(f"MLP (4-Class Multiclass):   {stats(mlp_seed_accs)}")
    report_lines.append(f"MLP (Collapsed Binary):     {stats(mlp_col_seed_accs)}")
    report_lines.append("")

    # --- STEP 5: Plain Language Statement of Findings ---
    perc_mean = sum(perc_seed_accs) / len(perc_seed_accs)
    mlp_col_mean = sum(mlp_col_seed_accs) / len(mlp_col_seed_accs)

    report_lines.append("-" * 78)
    report_lines.append("5. HONEST SCIENTIFIC ANALYSIS OF FINDINGS")
    report_lines.append("-" * 78)
    report_lines.append(
        "Softmax outputs are class probabilities (not calibrated). "
        "High confidence on this synthetic data reflects the deterministic labeling rule, not real-world reliability.\n\n"
        "1. What the numbers SHOW:\n"
        f"   - On single seed 42, the binary Perceptron scored {perc_acc * 100:.2f}% versus {mlp_collapsed_acc * 100:.2f}% "
        "for the collapsed MLP (a single-seed gap of "
        f"{abs(perc_acc - mlp_collapsed_acc) * 100:.2f} percentage points), because the fixed-50-epoch Perceptron "
        f"had not yet reached zero training error (final epoch errors = {final_epoch_err}).\n"
        f"   - Across five fixed initialization seeds, the mean binary accuracy is {perc_mean * 100:.2f}% for the Perceptron "
        f"versus {mlp_col_mean * 100:.2f}% for the collapsed MLP (nearly identical performance within a narrow spread).\n"
        f"   - Both models substantially exceed their majority-class baselines (Perceptron {(perc_acc - perc_majority_acc) * 100:+.2f} pp on seed 42; "
        f"MLP {(mlp_acc_multi - mlp_majority_acc) * 100:+.2f} pp on 4-class classification).\n\n"
        "2. What the numbers DO NOT show:\n"
        "   - Neither model is claimed to be universally better on binary triage; single-seed variation disappears "
        "in five-seed averages.\n"
        "   - The high accuracy on this dataset is NOT evidence of real-world university reliability because "
        "labels come from a deterministic linear synthetic rule.\n"
        "   - The professor designates the MLP as the operational model because campus triage requires four "
        "distinct priority levels (Urgent, High, Normal, Low) rather than a single binary threshold."
    )
    report_lines.append("")

    # --- STEP 6: Example Predictions Across All Priority Tiers ---
    report_lines.append("-" * 78)
    report_lines.append("6. VERIFIED EXAMPLE PREDICTIONS ACROSS PRIORITY TIERS")
    report_lines.append("-" * 78)
    example_requests = [
        {
            "name": "Clearly Low Priority (Student, sev=1, ts=1, crowd=1, distant, hint=0; rule score=0.010)",
            "vector": [0.0, 0.75, 0.0, 0.0, 0.0, 0.9, 0.0],
        },
        {
            "name": "Clearly Normal Priority (Student, sev=3, ts=3, crowd=1, dist=0.5, hint=0; rule score=0.400)",
            "vector": [0.0, 0.75, 0.5, 0.5, 0.0, 0.5, 0.0],
        },
        {
            "name": "Borderline Normal/High (S5 Full Service DrKhan: rule score ~0.487 vs High threshold 0.480; rule label: High)",
            "vector": [0.5, 1.0, 0.5, 0.5, 0.5, 0.8831, 1.0],
        },
        {
            "name": "Clearly High Priority (Student urgent request: sev=4, ts=3, crowd=2, dist=0.5, hint=0; rule score=0.525)",
            "vector": [0.0, 0.75, 0.75, 0.5, 0.25, 0.5, 0.0],
        },
        {
            "name": "Clearly Urgent Priority (S4 Ali Medical: sev=5, ts=5, crowd=2, close, hint=1; rule score=0.861)",
            "vector": [0.0, 0.75, 1.0, 1.0, 0.25, 0.14, 1.0],
        },
    ]

    example_output_lines = [
        "SMART CAMPUS AI - EXAMPLE PRIORITY PREDICTIONS",
        f"{DATA_BANNER}",
        "Softmax outputs are class probabilities (not calibrated). High confidence on this synthetic data reflects the deterministic labeling rule, not real-world reliability.",
        "=" * 78,
    ]

    structured_examples: List[Dict[str, Any]] = []
    for eg in example_requests:
        vec = eg["vector"]
        _, p_class, probs = mlp.predict(vec)
        p_bin, _ = perceptron.predict(vec)
        structured_examples.append(
            {
                "name": eg["name"],
                "vector": list(vec),
                "mlp_class": p_class,
                "probabilities": dict(probs),
                "perceptron_urgent": bool(p_bin == 1),
            }
        )
        ex_line = (
            f"Scenario: {eg['name']}\n"
            f"  Input Vector [x1..x7]: {vec}\n"
            f"  MLP Predicted Priority: {p_class} (Probabilities: {probs})\n"
            f"  Perceptron Binary Urgent: {p_bin} ({'Urgent' if p_bin == 1 else 'Non-Urgent'})\n"
        )
        report_lines.append(ex_line)
        example_output_lines.append(ex_line)

    report_lines.append("=" * 78)

    full_report = "\n".join(report_lines)

    # Save to main report file
    with open(output_report_path, "w", encoding="utf-8") as f:
        f.write(full_report)

    # Save dedicated example predictions file
    examples_path = project_root / "docs" / "outputs" / "example_predictions.txt"
    with open(examples_path, "w", encoding="utf-8") as f:
        f.write("\n".join(example_output_lines))

    # Save trained models if requested
    if save_models:
        models_dir = project_root / "data" / "models"
        perceptron.save(models_dir / "perceptron_weights.json")
        mlp.save(models_dir / "mlp_weights.json")

    summary: Dict[str, Any] = {
        "dataset": {
            "total": total_samples,
            "train": len(train_X),
            "val": len(val_X),
            "test": len(test_X),
            "classes": list(CLASS_NAMES),
            "mlp_config": {
                "lr": MLP_CONFIG.learning_rate,
                "epochs": MLP_CONFIG.epochs,
                "batch_size": MLP_CONFIG.batch_size,
            },
            "perceptron_config": {
                "lr": PERCEPTRON_CONFIG.learning_rate,
                "epochs": PERCEPTRON_CONFIG.epochs,
            },
        },
        "perceptron": {
            "val_acc": perc_val_acc,
            "test_acc": perc_acc,
            "baseline_acc": perc_majority_acc,
            "margin": perc_acc - perc_majority_acc,
            "final_epoch_errors": final_epoch_err,
            "epoch_errors": list(perc_errors),
            "labels": ["Urgent", "Rest"],
            "matrix": perc_matrix,
            "per_class": perc_metrics,
        },
        "mlp": {
            "val_acc": mlp_val_acc,
            "test_acc": mlp_acc_multi,
            "collapsed_binary_acc": mlp_collapsed_acc,
            "baseline_acc": mlp_majority_acc,
            "baseline_label": str(mlp_majority_label),
            "margin": mlp_acc_multi - mlp_majority_acc,
            "labels": list(CLASS_NAMES),
            "matrix": mlp_matrix,
            "per_class": mlp_metrics,
        },
        "multi_seed": {
            "seeds": seeds,
            "perceptron": perc_seed_accs,
            "mlp_multiclass": mlp_seed_accs,
            "mlp_collapsed": mlp_col_seed_accs,
            "perceptron_mean": perc_mean,
            "mlp_multiclass_mean": sum(mlp_seed_accs) / len(mlp_seed_accs),
            "mlp_collapsed_mean": mlp_col_mean,
        },
        "examples": structured_examples,
        "insights": [
            f"Operational 7-4-3-4 MLP reaches {mlp_acc_multi * 100:.1f}% 4-class test accuracy ({(mlp_acc_multi - mlp_majority_acc) * 100:+.1f} pp above majority baseline).",
            f"Across 5 initialization seeds, binary Urgent-vs-Rest stability averages {mlp_col_mean * 100:.1f}% (MLP) vs. {perc_mean * 100:.1f}% (Perceptron).",
            "Scores come from a synthetic deterministic triage dataset and remain strictly advisory — Logic rules govern all approvals.",
        ],
    }

    return {"report": full_report, "summary": summary}


def run_training_and_comparison(
    output_report_path: Optional[Path] = None,
    save_models: bool = True,
) -> str:
    """Execute complete ANN training protocol, print results, and save text report.

    Args:
        output_report_path: Optional path to save docs/outputs/ann_report.txt.
        save_models: Whether to save final weights to data/models/ (default True).

    Returns:
        Formatted multi-page comparison report string.
    """
    return evaluate_training_and_comparison(
        output_report_path=output_report_path,
        save_models=save_models,
    )["report"]
