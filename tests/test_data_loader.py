"""
Unit Tests for OSPI Data Loader
Validates schema validation, missing column handling, and stratified train/test splitting.
"""

import pandas as pd
import pytest

from src.data_loader import (
    load_dataset,
    validate_dataset_schema,
    get_train_test_data,
    get_dataset_summary,
)
from src.config import ALL_RAW_FEATURES, TARGET_COLUMN


def test_dataset_loading_and_shape():
    """Validates that real dataset loads with expected dimensions and columns."""
    df = load_dataset()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 12330
    assert df.shape[1] == 18
    for col in ALL_RAW_FEATURES:
        assert col in df.columns
    assert TARGET_COLUMN in df.columns


def test_schema_validation_catches_missing_columns():
    """Ensures schema validator raises ValueError on missing features or target."""
    df_broken = pd.DataFrame([{"Administrative": 1, "Informational": 0}])

    with pytest.raises(ValueError, match="Missing required feature columns"):
        validate_dataset_schema(df_broken, require_target=False)

    df_no_target = pd.DataFrame([{col: 0 for col in ALL_RAW_FEATURES}])
    with pytest.raises(ValueError, match="Target column 'Revenue' is missing"):
        validate_dataset_schema(df_no_target, require_target=True)


def test_stratified_train_test_split_consistency():
    """Ensures 80/20 train/test split maintains exact class proportions."""
    df = load_dataset()
    X_train, X_test, y_train, y_test = get_train_test_data(df, test_size=0.20, random_state=42)

    assert len(X_train) == 9864
    assert len(X_test) == 2466

    # Both train and test sets should maintain ~15.47% positive class
    train_rate = y_train.mean()
    test_rate = y_test.mean()

    assert pytest.approx(train_rate, abs=0.005) == 0.1547
    assert pytest.approx(test_rate, abs=0.005) == 0.1547


def test_dataset_summary_statistics():
    """Validates summary dictionary calculations."""
    df = load_dataset()
    summary = get_dataset_summary(df)

    assert summary["total_sessions"] == 12330
    assert summary["purchases"] == 1908
    assert summary["non_purchases"] == 10422
    assert summary["conversion_rate_pct"] == 15.47
    assert summary["imbalance_ratio"] == 5.46
