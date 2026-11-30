"""
Unit Tests for OSPI Prediction Engine
Validates single session prediction, probability bounds, batch CSV inference, and error handling.
"""

from pathlib import Path
import pandas as pd
import pytest

from src.predict import (
    validate_session_dict,
    predict_single_session,
    predict_csv_batch,
    interpret_purchase_intent,
)
from src.config import SAMPLE_PRESETS, REPORTS_DIR


def test_validate_session_dict_valid_inputs():
    """Ensures valid session dictionary passes validation."""
    valid_session = SAMPLE_PRESETS["high_intent_shopper"]["features"]
    is_valid, err = validate_session_dict(valid_session)
    assert is_valid is True
    assert err is None


def test_validate_session_dict_catches_invalid_month():
    """Ensures invalid month string is caught."""
    bad_session = SAMPLE_PRESETS["high_intent_shopper"]["features"].copy()
    bad_session["Month"] = "InvalidMonth"
    is_valid, err = validate_session_dict(bad_session)
    assert is_valid is False
    assert "Invalid Month" in err


def test_validate_session_dict_catches_negative_page_counts():
    """Ensures negative page counts violate numeric bounds."""
    bad_session = SAMPLE_PRESETS["high_intent_shopper"]["features"].copy()
    bad_session["ProductRelated"] = -5
    is_valid, err = validate_session_dict(bad_session)
    assert is_valid is False
    assert "outside valid range" in err


def test_predict_single_session_high_intent():
    """Tests live inference on high-intent preset."""
    high_intent = SAMPLE_PRESETS["high_intent_shopper"]["features"]
    result = predict_single_session(high_intent)

    assert result["prediction"] in [0, 1]
    assert 0.0 <= result["purchase_probability"] <= 1.0
    assert 0.0 <= result["purchase_probability_pct"] <= 100.0
    assert "interpretation" in result
    assert "engineered_summary" in result
    assert result["engineered_summary"]["TotalPages"] == 28


def test_predict_single_session_immediate_bounce():
    """Tests live inference on immediate bounce preset."""
    bounce_session = SAMPLE_PRESETS["immediate_bounce"]["features"]
    result = predict_single_session(bounce_session)

    assert result["prediction"] in [0, 1]
    assert 0.0 <= result["purchase_probability"] <= 1.0
    # Immediate bounce with PageValues=0 typically produces low purchase probability
    assert result["purchase_probability"] < 0.50


def test_batch_csv_prediction_pipeline(tmp_path):
    """Tests batch prediction from an input CSV to an output CSV without requiring Revenue column."""
    input_file = Path("data/sample_sessions.csv")
    output_file = tmp_path / "test_predictions_out.csv"

    assert input_file.exists(), "data/sample_sessions.csv must exist"

    predict_csv_batch(input_file, output_file)

    assert output_file.exists()
    df_out = pd.read_csv(output_file)
    assert len(df_out) == 10
    assert "Predicted_Revenue" in df_out.columns
    assert "Purchase_Probability_Pct" in df_out.columns
    assert "Purchase_Intent" in df_out.columns


def test_interpret_purchase_intent_thresholds():
    """Validates intent category assignment across probability spectrum."""
    cat_high, _ = interpret_purchase_intent(0.85)
    assert "Very High" in cat_high

    cat_mid, _ = interpret_purchase_intent(0.35)
    assert "Moderate" in cat_mid

    cat_low, _ = interpret_purchase_intent(0.05)
    assert "Very Low" in cat_low
