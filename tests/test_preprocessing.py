"""
Unit Tests for OSPI Preprocessing Module
Validates ColumnTransformer outputs, pipeline construction, and unknown category resilience.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import ALL_RAW_FEATURES, ALL_NUMERICAL_FEATURES, CATEGORICAL_FEATURES
from src.data_loader import load_dataset
from src.preprocessing import (
    build_preprocessor,
    build_model_pipeline,
    get_transformed_feature_names,
)
from src.feature_engineering import add_engineered_features


def test_column_transformer_fitting_and_transform():
    """Validates that ColumnTransformer fits on engineered features and outputs dense array."""
    df = load_dataset().head(100)
    df_eng = add_engineered_features(df[ALL_RAW_FEATURES])

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(df_eng)

    assert isinstance(transformed, np.ndarray)
    assert transformed.shape[0] == 100
    assert transformed.shape[1] > len(ALL_NUMERICAL_FEATURES)  # Expanded by one-hot encoding
    assert not np.isnan(transformed).any()


def test_handling_unknown_categories_at_inference():
    """Ensures OneHotEncoder handle_unknown='ignore' prevents crashes on novel categories."""
    df_train = pd.DataFrame([
        {
            "Administrative": 1, "Administrative_Duration": 10.0,
            "Informational": 0, "Informational_Duration": 0.0,
            "ProductRelated": 5, "ProductRelated_Duration": 100.0,
            "BounceRates": 0.0, "ExitRates": 0.02, "PageValues": 10.0, "SpecialDay": 0.0,
            "Month": "Nov", "OperatingSystems": 2, "Browser": 2, "Region": 1,
            "TrafficType": 2, "VisitorType": "Returning_Visitor", "Weekend": True,
        },
        {
            "Administrative": 0, "Administrative_Duration": 0.0,
            "Informational": 0, "Informational_Duration": 0.0,
            "ProductRelated": 1, "ProductRelated_Duration": 10.0,
            "BounceRates": 0.1, "ExitRates": 0.1, "PageValues": 0.0, "SpecialDay": 0.0,
            "Month": "May", "OperatingSystems": 1, "Browser": 1, "Region": 2,
            "TrafficType": 1, "VisitorType": "New_Visitor", "Weekend": False,
        },
    ])
    y_train = [1, 0]

    pipeline = build_model_pipeline(LogisticRegression())
    pipeline.fit(df_train, y_train)

    # Test with unseen category values (e.g. Month='UnseenMonth', VisitorType='ForeignShopper')
    df_unseen = pd.DataFrame([{
        "Administrative": 1, "Administrative_Duration": 10.0,
        "Informational": 0, "Informational_Duration": 0.0,
        "ProductRelated": 5, "ProductRelated_Duration": 100.0,
        "BounceRates": 0.0, "ExitRates": 0.02, "PageValues": 10.0, "SpecialDay": 0.0,
        "Month": "UnseenMonth", "OperatingSystems": 99, "Browser": 99, "Region": 99,
        "TrafficType": 99, "VisitorType": "ForeignShopper", "Weekend": False,
    }])

    # Must predict without raising unknown category exceptions
    pred = pipeline.predict(df_unseen)
    proba = pipeline.predict_proba(df_unseen)

    assert pred[0] in [0, 1]
    assert 0.0 <= proba[0, 1] <= 1.0


def test_get_transformed_feature_names():
    """Validates retrieval of feature names after transformation."""
    df = load_dataset().head(50)
    df_eng = add_engineered_features(df[ALL_RAW_FEATURES])

    preprocessor = build_preprocessor()
    preprocessor.fit(df_eng)
    feature_names = get_transformed_feature_names(preprocessor)

    assert len(feature_names) > len(ALL_NUMERICAL_FEATURES)
    for num_col in ALL_NUMERICAL_FEATURES:
        assert num_col in feature_names
