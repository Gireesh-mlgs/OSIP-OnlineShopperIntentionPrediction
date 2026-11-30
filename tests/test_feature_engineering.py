"""
Unit Tests for OSPI Feature Engineering
Validates mathematical calculations, safe zero division, and transformer functionality.
"""

import pandas as pd
import numpy as np
import pytest

from src.feature_engineering import add_engineered_features, FeatureEngineer
from src.config import ENGINEERED_NUMERICAL_FEATURES


def test_add_engineered_features_standard_values():
    """Validates exact arithmetic calculation of the 6 domain features."""
    sample_df = pd.DataFrame([{
        "Administrative": 2,
        "Administrative_Duration": 50.0,
        "Informational": 1,
        "Informational_Duration": 25.0,
        "ProductRelated": 7,
        "ProductRelated_Duration": 425.0,
        "BounceRates": 0.01,
        "ExitRates": 0.03,
        "Month": "Nov",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,
        "VisitorType": "Returning_Visitor",
        "Weekend": True,
    }])

    res = add_engineered_features(sample_df)

    # 1. TotalPages = 2 + 1 + 7 = 10
    assert res["TotalPages"].iloc[0] == 10.0

    # 2. TotalDuration = 50 + 25 + 425 = 500.0
    assert res["TotalDuration"].iloc[0] == 500.0

    # 3. AvgTimePerPage = 500 / 10 = 50.0
    assert res["AvgTimePerPage"].iloc[0] == 50.0

    # 4. ProductPageShare = (7 / 10) * 100 = 70.0%
    assert res["ProductPageShare"].iloc[0] == 70.0

    # 5. ProductDurationShare = (425 / 500) * 100 = 85.0%
    assert res["ProductDurationShare"].iloc[0] == 85.0

    # 6. ExitBounceGap = 0.03 - 0.01 = 0.02
    assert pytest.approx(res["ExitBounceGap"].iloc[0], 0.0001) == 0.02


def test_zero_pages_and_zero_duration_safe_division():
    """Ensures no division-by-zero crashes when total pages or total duration are 0."""
    zero_df = pd.DataFrame([{
        "Administrative": 0,
        "Administrative_Duration": 0.0,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 0,
        "ProductRelated_Duration": 0.0,
        "BounceRates": 0.20,
        "ExitRates": 0.20,
    }])

    res = add_engineered_features(zero_df)

    assert res["TotalPages"].iloc[0] == 0.0
    assert res["TotalDuration"].iloc[0] == 0.0
    assert res["AvgTimePerPage"].iloc[0] == 0.0
    assert res["ProductPageShare"].iloc[0] == 0.0
    assert res["ProductDurationShare"].iloc[0] == 0.0
    assert res["ExitBounceGap"].iloc[0] == 0.0
    assert not np.isnan(res["AvgTimePerPage"].iloc[0])
    assert not np.isinf(res["AvgTimePerPage"].iloc[0])


def test_missing_values_handling():
    """Ensures missing numerical columns are safely defaulted to 0 without breaking."""
    incomplete_df = pd.DataFrame([{
        "ProductRelated": 5,
        "ProductRelated_Duration": 150.0,
        "ExitRates": 0.04,
        # Admin and Info columns omitted
    }])

    res = add_engineered_features(incomplete_df)
    assert res["TotalPages"].iloc[0] == 5.0
    assert res["TotalDuration"].iloc[0] == 150.0
    assert res["AvgTimePerPage"].iloc[0] == 30.0
    assert res["ProductPageShare"].iloc[0] == 100.0


def test_feature_engineer_transformer():
    """Validates Scikit-Learn transformer API compliance (fit, transform)."""
    transformer = FeatureEngineer()
    df = pd.DataFrame([{"Administrative": 1, "Informational": 0, "ProductRelated": 2}])
    fitted = transformer.fit(df)
    assert fitted is transformer

    transformed = transformer.transform(df)
    assert isinstance(transformed, pd.DataFrame)
    for col in ENGINEERED_NUMERICAL_FEATURES:
        assert col in transformed.columns
