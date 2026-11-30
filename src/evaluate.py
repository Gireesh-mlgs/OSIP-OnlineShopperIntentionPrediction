"""
OSPI Model Evaluation & Benchmarking Module
Loads serialized models from disk, calculates test set metrics, prints comparison tables,
formats confusion matrices, explains trade-offs, and creates offline evaluation plots.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Optional

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

from src.config import (
    MODELS_DIR,
    REPORTS_DIR,
    PRIMARY_RANKING_METRIC,
    SECONDARY_RANKING_METRIC,
)
from src.data_loader import load_dataset, get_train_test_data


def load_model_pipeline(model_key: str):
    """Loads a specific pipeline from the models directory."""
    path = MODELS_DIR / f"{model_key}.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model '{model_key}' was not found at {path}.\n"
            f"Please run model training first: python -m src.train"
        )
    return joblib.load(path)


def generate_evaluation_plots(
    models_dict: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path = REPORTS_DIR,
) -> None:
    """
    Renders offline evaluation plots (Confusion Matrices and ROC Curves)
    using Matplotlib and saves them to the reports directory.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive headless backend
        import matplotlib.pyplot as plt

        output_dir.mkdir(parents=True, exist_ok=True)

        # Plot 1: Combined ROC Curves
        plt.figure(figsize=(8, 6))
        for key, pipeline in models_dict.items():
            if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
                y_proba = pipeline.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_proba)
                auc_score = roc_auc_score(y_test, y_proba)
                plt.plot(fpr, tpr, lw=2, label=f"{key.replace('_', ' ').title()} (AUC = {auc_score:.3f})")

        plt.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--", label="Random Chance (0.50)")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
        plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
        plt.title("ROC Curves Comparison - Online Shopper Purchase Intention", fontsize=12, fontweight="bold")
        plt.legend(loc="lower right", fontsize=9)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        roc_path = output_dir / "roc_curves.png"
        plt.savefig(roc_path, dpi=200)
        plt.close()
        print(f"[OK] Generated ROC curve comparison plot: {roc_path}")

        # Plot 2: Best Model Confusion Matrix Heatmap
        best_key = "random_forest" if "random_forest" in models_dict else list(models_dict.keys())[0]
        best_pipeline = models_dict[best_key]
        y_pred = best_pipeline.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        fig, ax = plt.subplots(figsize=(6, 5))
        cax = ax.matshow(cm, cmap=plt.cm.Blues, alpha=0.85)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    x=j, y=i, s=f"{cm[i, j]:,}",
                    va="center", ha="center", size=14, weight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "black"
                )

        fig.colorbar(cax)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["No Purchase (0)", "Purchase (1)"], fontsize=10)
        ax.set_yticklabels(["No Purchase (0)", "Purchase (1)"], fontsize=10)
        ax.set_xlabel("Predicted Shopper Outcome", fontsize=11, labelpad=8)
        ax.set_ylabel("Actual Shopper Outcome", fontsize=11, labelpad=8)
        ax.set_title(f"Confusion Matrix ({best_key.replace('_', ' ').title()})", fontsize=12, fontweight="bold", pad=12)
        plt.tight_layout()

        cm_path = output_dir / "confusion_matrix.png"
        plt.savefig(cm_path, dpi=200)
        plt.close()
        print(f"[OK] Generated Confusion Matrix plot: {cm_path}")

    except Exception as err:
        print(f"[!] Note: Could not generate offline plots: {err}")


def print_confusion_matrix_ascii(cm: list, model_name: str) -> None:
    """Prints a clear ASCII representation of a binary confusion matrix."""
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    total = tn + fp + fn + tp
    actual_pos = fn + tp
    actual_neg = tn + fp

    print(f"\n--- Confusion Matrix: {model_name} (Hold-Out Test: {total:,} sessions) ---")
    print("                    Actual Non-Buyers (0)   Actual Buyers (1)    Row Total")
    print(f"  Predicted No (0)   TN: {tn:>6,} (Correct)   FN: {fn:>6,} (Missed)     {tn+fn:>7,}")
    print(f"  Predicted Yes (1)  FP: {fp:>6,} (False Alm) TP: {tp:>6,} (Captured)   {fp+tp:>7,}")
    print(f"  Column Total       {actual_neg:>12,}            {actual_pos:>10,}")
    print(f"  -> Buyer Recall (Sensitivity): {tp / actual_pos * 100:.2f}% ({tp}/{actual_pos} buyers captured)")
    print(f"  -> Precision:                  {tp / (tp + fp) * 100:.2f}% ({tp}/{tp+fp} predicted buyers bought)")


def evaluate_saved_models(
    model_name: Optional[str] = None,
    generate_plots: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates all or a selected saved model from disk on the hold-out test set.
    """
    print("\n========================================================")
    print("      OSPI - SAVED MODEL BENCHMARK & EVALUATION         ")
    print("========================================================")

    # 1. Load data
    df = load_dataset()
    _, X_test, _, y_test = get_train_test_data(df)
    print(f"[*] Evaluating on hold-out test set: {len(X_test):,} sessions")
    print(f"[*] Actual purchases in test set:   {y_test.sum():,} ({y_test.mean()*100:.2f}%)\n")

    # 2. Identify models to evaluate
    model_keys = ["random_forest", "svm", "logistic_regression", "decision_tree", "knn"]
    if model_name:
        if model_name not in model_keys:
            raise ValueError(f"Unknown model '{model_name}'. Choose from: {model_keys}")
        model_keys = [model_name]

    loaded_pipelines: Dict[str, Any] = {}
    metrics_summary: Dict[str, Any] = {}

    for key in model_keys:
        try:
            pipeline = load_model_pipeline(key)
            loaded_pipelines[key] = pipeline

            y_pred = pipeline.predict(X_test)
            if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
                y_proba = pipeline.predict_proba(X_test)[:, 1]
            elif hasattr(pipeline.named_steps["classifier"], "decision_function"):
                y_proba = pipeline.decision_function(X_test)
            else:
                y_proba = y_pred

            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred, zero_division=0))
            rec = float(recall_score(y_test, y_pred, zero_division=0))
            f1 = float(f1_score(y_test, y_pred, zero_division=0))
            auc = float(roc_auc_score(y_test, y_proba))
            cm = confusion_matrix(y_test, y_pred).tolist()

            display_name = key.replace("_", " ").title()
            metrics_summary[key] = {
                "name": display_name,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "roc_auc": round(auc, 4),
                "confusion_matrix": cm,
            }
        except FileNotFoundError as e:
            print(f"[!] Warning: {e}")

    if not metrics_summary:
        print("[!] No trained models found to evaluate. Run 'python -m src.train' first.")
        return {}

    # 3. Print Comparison Table
    best_key = max(
        metrics_summary.keys(),
        key=lambda k: (metrics_summary[k][PRIMARY_RANKING_METRIC], metrics_summary[k][SECONDARY_RANKING_METRIC]),
    )

    header = f"{'Model':<24} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<8} {'ROC-AUC':<9}"
    print(header)
    print("-" * len(header))
    for k, m in metrics_summary.items():
        prefix = "* " if k == best_key else "  "
        print(
            f"{prefix + m['name']:<24} "
            f"{m['accuracy']*100:>7.2f}%   "
            f"{m['precision']*100:>7.2f}%   "
            f"{m['recall']*100:>7.2f}%   "
            f"{m['f1']:>6.4f}  "
            f"{m['roc_auc']:>7.4f}"
        )
    print("-" * len(header))

    # 4. Display Confusion Matrices
    for k, m in metrics_summary.items():
        print_confusion_matrix_ascii(m["confusion_matrix"], m["name"])

    # 5. Explain Business Selection Criteria
    print("\n========================================================")
    print("         MODEL SELECTION CRITERIA & TRADE-OFFS          ")
    print("========================================================")
    best = metrics_summary[best_key]
    print(f"1. Primary Selection Metric: ROC-AUC ({best['roc_auc']:.4f})")
    print(
        "   - ROC-AUC measures overall discriminative ability across every potential threshold.\n"
        "   - It is independent of base class distribution and insensitive to threshold choice."
    )
    print(f"2. Business Trade-Off (Recall vs. Precision):")
    print(
        f"   - Selected model '{best['name']}' detects {best['recall']*100:.2f}% of converted shoppers.\n"
        "   - False Negatives (missed buyers) lose actual gross revenue.\n"
        "   - False Positives (non-buyers given promotional vouchers) incur minimal coupon cost.\n"
        "   - Therefore, a model with ~80% Recall and balanced Precision is superior to a naive 85% accuracy model."
    )

    # 6. Generate Matplotlib plots
    if generate_plots and len(loaded_pipelines) > 0:
        print("\n[*] Generating offline visualization plots...")
        generate_evaluation_plots(loaded_pipelines, X_test, y_test)

    return metrics_summary


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate saved OSPI models on the hold-out test set.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["random_forest", "svm", "logistic_regression", "decision_tree", "knn"],
        help="Evaluate a specific model instead of all five.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable Matplotlib offline plot generation.",
    )

    args = parser.parse_args()
    evaluate_saved_models(model_name=args.model, generate_plots=not args.no_plot)


if __name__ == "__main__":
    main()
