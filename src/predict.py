"""
OSPI Prediction Engine
Executes inference on individual sessions or batch CSV files using serialized Scikit-Learn pipelines.
Validates inputs, computes engineered behavioral signals, and outputs probabilistic intent assessments.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Any, Union, Optional, Tuple

import joblib
import pandas as pd
import numpy as np

from src.config import (
    MODELS_DIR,
    ALL_RAW_FEATURES,
    NUMERICAL_RAW_FEATURES,
    CATEGORICAL_FEATURES,
    VALID_MONTHS,
    VALID_VISITOR_TYPES,
    NUMERIC_BOUNDS,
    SAMPLE_PRESETS,
)


def load_inference_pipeline(model_name: Optional[str] = None):
    """
    Loads the requested pipeline or falls back to 'best_model.joblib' or 'random_forest.joblib'.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if model_name:
        path = MODELS_DIR / f"{model_name}.joblib"
    else:
        candidates = [
            MODELS_DIR / "best_model.joblib",
            MODELS_DIR / "random_forest.joblib",
            MODELS_DIR / "svm.joblib",
            MODELS_DIR / "logistic_regression.joblib",
        ]
        path = next((p for p in candidates if p.exists()), None)

    if path is None or not path.exists():
        raise FileNotFoundError(
            f"No trained model pipeline found at: {path or MODELS_DIR}.\n"
            f"Please run model training first: python -m src.train"
        )

    pipeline = joblib.load(path)
    return pipeline, path.stem


def validate_session_dict(session: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """
    Strictly validates input values against data schema and physical ranges.
    Returns (is_valid, error_message).
    """
    # Check for missing features
    missing = [f for f in ALL_RAW_FEATURES if f not in session]
    if missing:
        return False, f"Missing required feature(s): {missing}"

    # Validate numeric bounds
    for col, bounds in NUMERIC_BOUNDS.items():
        if col in session:
            try:
                val = float(session[col])
            except (ValueError, TypeError):
                return False, f"Feature '{col}' must be numeric, got: {session[col]}"

            if val < bounds["min"] or val > bounds["max"]:
                return False, (
                    f"Feature '{col}' value {val} is outside valid range "
                    f"[{bounds['min']}, {bounds['max']}]."
                )

    # Validate Month
    month_val = str(session["Month"]).strip()
    if month_val not in VALID_MONTHS:
        return False, f"Invalid Month '{month_val}'. Allowed: {VALID_MONTHS}"

    # Validate VisitorType
    vtype_val = str(session["VisitorType"]).strip()
    if vtype_val not in VALID_VISITOR_TYPES:
        return False, f"Invalid VisitorType '{vtype_val}'. Allowed: {VALID_VISITOR_TYPES}"

    # Validate Weekend
    weekend_val = session["Weekend"]
    if not isinstance(weekend_val, (bool, int, np.bool_)):
        if str(weekend_val).lower() not in ["true", "false", "1", "0", "yes", "no"]:
            return False, f"Weekend must be boolean (True/False), got: {weekend_val}"

    return True, None


def interpret_purchase_intent(probability: float) -> Tuple[str, str]:
    """
    Provides a human-readable interpretation of model purchase probability.
    Does not overstate certainty and reflects the baseline class distribution (~15.5%).
    """
    prob_pct = probability * 100.0

    if prob_pct >= 75.0:
        category = "Very High Purchase Readiness"
        text = (
            "This session exhibits strong commercial purchase signals (high PageValue, low exit rates, "
            "and deep catalog engagement). The visitor is highly likely to complete checkout."
        )
    elif prob_pct >= 50.0:
        category = "High Purchase Intent"
        text = (
            "Session indicators suggest high active consideration. The shopper is exploring items with "
            "substantially above-average purchase propensity."
        )
    elif prob_pct >= 25.0:
        category = "Moderate / Exploring Intent"
        text = (
            "The visitor demonstrates browsing interest above the baseline 15% conversion rate, "
            "but has not yet engaged with high-value checkout milestones."
        )
    elif prob_pct >= 10.0:
        category = "Low Intent / Window Shopping"
        text = (
            "The visitor is passively browsing. The likelihood of an immediate transaction is low "
            "without promotional nudges or price incentives."
        )
    else:
        category = "Very Low Intent / Imminent Exit"
        text = (
            "High bounce or exit signals detected with zero PageValue. The session is likely to "
            "conclude without a transaction."
        )

    return category, text


def predict_single_session(
    session: Dict[str, Any],
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Performs live inference on a single session dictionary.
    """
    is_valid, err = validate_session_dict(session)
    if not is_valid:
        raise ValueError(f"Input validation error: {err}")

    pipeline, loaded_model_name = load_inference_pipeline(model_name)
    df_single = pd.DataFrame([session])

    # Predict Class
    pred_class = int(pipeline.predict(df_single)[0])

    # Predict Probability
    if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
        prob_buyer = float(pipeline.predict_proba(df_single)[0, 1])
    else:
        prob_buyer = float(pred_class)

    category, interpretation = interpret_purchase_intent(prob_buyer)

    # Compute engineered features for inspectability
    total_pages = float(session["Administrative"]) + float(session["Informational"]) + float(session["ProductRelated"])
    total_duration = float(session["Administrative_Duration"]) + float(session["Informational_Duration"]) + float(session["ProductRelated_Duration"])
    avg_time_per_page = (total_duration / total_pages) if total_pages > 0 else 0.0

    return {
        "prediction": pred_class,
        "prediction_label": "Purchase likely" if pred_class == 1 else "No purchase likely",
        "purchase_probability": round(prob_buyer, 4),
        "purchase_probability_pct": round(prob_buyer * 100.0, 1),
        "intent_category": category,
        "interpretation": interpretation,
        "model_used": loaded_model_name.replace("_", " ").title(),
        "engineered_summary": {
            "TotalPages": int(total_pages),
            "TotalDurationSec": round(total_duration, 1),
            "AvgTimePerPageSec": round(avg_time_per_page, 1),
            "ExitBounceGap": round(float(session["ExitRates"]) - float(session["BounceRates"]), 4),
        },
    }


def predict_csv_batch(
    input_csv: Path,
    output_csv: Path,
    model_name: Optional[str] = None,
) -> None:
    """
    Performs batch predictions on a CSV file and writes results to output_csv.
    Does NOT require 'Revenue' in input_csv.
    """
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV file not found: {input_csv}")

    print(f"\n[*] Reading sessions from: {input_csv}")
    df_in = pd.read_csv(input_csv)
    print(f"[*] Total rows to predict: {len(df_in):,}")

    # Validate features present
    missing = [f for f in ALL_RAW_FEATURES if f not in df_in.columns]
    if missing:
        raise ValueError(f"Input CSV missing required features ({len(missing)}): {missing}")

    pipeline, loaded_model = load_inference_pipeline(model_name)
    print(f"[*] Running inference using model pipeline: {loaded_model}")

    t0 = time.perf_counter()
    preds = pipeline.predict(df_in[ALL_RAW_FEATURES])

    if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
        probas = pipeline.predict_proba(df_in[ALL_RAW_FEATURES])[:, 1]
    else:
        probas = preds.astype(float)

    elapsed = time.perf_counter() - t0

    df_out = df_in.copy()
    df_out["Predicted_Revenue"] = preds
    df_out["Predicted_Outcome"] = np.where(preds == 1, "Purchase", "No Purchase")
    df_out["Purchase_Probability_Pct"] = np.round(probas * 100.0, 2)
    df_out["Purchase_Intent"] = [interpret_purchase_intent(p)[0] for p in probas]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_csv, index=False)

    print(f"[OK] Batch inference complete in {elapsed:.3f}s ({elapsed/len(df_in)*1000:.2f} ms/row)")
    print(f"[OK] Predictions written to: {output_csv}")
    print(f"[*] Predicted buyers: {(preds == 1).sum():,} / {len(df_in):,} ({(preds == 1).mean()*100:.2f}%)")


def print_prediction_terminal(res: Dict[str, Any]) -> None:
    """Displays formatted prediction output in terminal."""
    print("\n" + "=" * 45)
    print("         OSPI PURCHASE INTELLIGENCE          ")
    print("=" * 45)
    print(f"Predicted outcome:     {res['prediction_label']}")
    print(f"Purchase probability:  {res['purchase_probability_pct']}%")
    print(f"Intent category:       {res['intent_category']}")
    print(f"Model used:            {res['model_used']}")
    print("-" * 45)
    print(f"Interpretation: {res['interpretation']}")
    print("-" * 45)
    print("Engineered Session Context:")
    eng = res["engineered_summary"]
    print(f"  - Total Pages:        {eng['TotalPages']}")
    print(f"  - Total Duration:     {eng['TotalDurationSec']}s ({eng['TotalDurationSec']/60:.1f} mins)")
    print(f"  - Avg Time Per Page:  {eng['AvgTimePerPageSec']}s")
    print(f"  - Exit-Bounce Gap:    {eng['ExitBounceGap']}")
    print("=" * 45 + "\n")


def prompt_manual_session_input() -> Dict[str, Any]:
    """Interactively guides the user through entering session parameters in terminal."""
    print("\n--- Interactive Shopper Session Input ---")
    print("Press Enter to accept standard default values indicated in [brackets].\n")

    def ask(prompt: str, default: Any, cast_fn=float, validator=None):
        while True:
            raw = input(f"{prompt} [{default}]: ").strip()
            if not raw:
                return default
            try:
                val = cast_fn(raw)
                if validator and not validator(val):
                    print("  [!] Value out of bounds, please re-enter.")
                    continue
                return val
            except Exception:
                print("  [!] Invalid format, please re-enter.")

    admin = ask("Administrative pages count", 3, int, lambda x: x >= 0)
    admin_dur = ask("Administrative duration (seconds)", 85.0, float, lambda x: x >= 0)
    info = ask("Informational pages count", 1, int, lambda x: x >= 0)
    info_dur = ask("Informational duration (seconds)", 30.0, float, lambda x: x >= 0)
    prod = ask("ProductRelated pages count", 24, int, lambda x: x >= 0)
    prod_dur = ask("ProductRelated duration (seconds)", 1250.0, float, lambda x: x >= 0)
    bounce = ask("Bounce rate (0.0 to 1.0)", 0.002, float, lambda x: 0.0 <= x <= 1.0)
    exit_r = ask("Exit rate (0.0 to 1.0)", 0.015, float, lambda x: 0.0 <= x <= 1.0)
    pv = ask("PageValues (historical revenue attribution)", 28.5, float, lambda x: x >= 0.0)
    special = ask("SpecialDay closeness (0.0 to 1.0)", 0.0, float, lambda x: 0.0 <= x <= 1.0)

    print(f"Available Months: {', '.join(VALID_MONTHS)}")
    month = ask("Month of session", "Nov", str, lambda x: x in VALID_MONTHS)

    os_val = ask("Operating System ID (1-8)", 2, int, lambda x: 1 <= x <= 20)
    browser = ask("Browser ID (1-13)", 2, int, lambda x: 1 <= x <= 20)
    region = ask("Region ID (1-9)", 1, int, lambda x: 1 <= x <= 20)
    traffic = ask("Traffic Type ID (1-20)", 2, int, lambda x: 1 <= x <= 30)

    print(f"Visitor Types: {', '.join(VALID_VISITOR_TYPES)}")
    vtype = ask("Visitor Type", "Returning_Visitor", str, lambda x: x in VALID_VISITOR_TYPES)

    wknd_raw = ask("Weekend session? (True/False)", "True", str)
    weekend = wknd_raw.lower() in ["true", "1", "yes", "t"]

    return {
        "Administrative": admin,
        "Administrative_Duration": admin_dur,
        "Informational": info,
        "Informational_Duration": info_dur,
        "ProductRelated": prod,
        "ProductRelated_Duration": prod_dur,
        "BounceRates": bounce,
        "ExitRates": exit_r,
        "PageValues": pv,
        "SpecialDay": special,
        "Month": month,
        "OperatingSystems": os_val,
        "Browser": browser,
        "Region": region,
        "TrafficType": traffic,
        "VisitorType": vtype,
        "Weekend": weekend,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Predict purchase intention for online shopping sessions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to an input CSV file containing session records.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reports/predictions.csv",
        help="Output CSV path for batch predictions.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        choices=list(SAMPLE_PRESETS.keys()),
        help="Run inference on a predefined sample session preset.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Specific model to use (random_forest, svm, logistic_regression, decision_tree, knn).",
    )

    args = parser.parse_args()

    # Batch CSV mode
    if args.input:
        predict_csv_batch(Path(args.input), Path(args.output), model_name=args.model)
        return

    # Sample preset mode
    if args.preset:
        preset_info = SAMPLE_PRESETS[args.preset]
        print(f"\n[*] Using preset: {preset_info['name']}")
        print(f"    Description:  {preset_info['description']}")
        res = predict_single_session(preset_info["features"], model_name=args.model)
        print_prediction_terminal(res)
        return

    # Interactive manual input mode
    try:
        session = prompt_manual_session_input()
        res = predict_single_session(session, model_name=args.model)
        print_prediction_terminal(res)
    except KeyboardInterrupt:
        print("\n[!] Prediction cancelled by user.")
        sys.exit(0)


if __name__ == "__main__":
    main()
