import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Base feature columns from the raw dataset
NUMERICAL_RAW_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

# Engineered feature names
ENGINEERED_NUMERICAL_FEATURES = [
    "TotalPages",
    "TotalDuration",
    "AvgTimePerPage",
    "ProductPageShare",
    "ProductDurationShare",
    "ExitBounceGap",
]

ALL_NUMERICAL_FEATURES = NUMERICAL_RAW_FEATURES + ENGINEERED_NUMERICAL_FEATURES


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes domain-specific engineered features safely.
    Handles zero division gracefully with numpy/pandas operations.
    """
    df_out = df.copy()

    # Total page views across categories
    df_out["TotalPages"] = (
        df_out["Administrative"].fillna(0)
        + df_out["Informational"].fillna(0)
        + df_out["ProductRelated"].fillna(0)
    )

    # Total browsing duration
    df_out["TotalDuration"] = (
        df_out["Administrative_Duration"].fillna(0)
        + df_out["Informational_Duration"].fillna(0)
        + df_out["ProductRelated_Duration"].fillna(0)
    )

    # Safe division helpers
    total_pages_safe = np.where(df_out["TotalPages"] > 0, df_out["TotalPages"], 1.0)
    total_duration_safe = np.where(df_out["TotalDuration"] > 0, df_out["TotalDuration"], 1.0)

    # Average time spent per page viewed
    df_out["AvgTimePerPage"] = np.where(
        df_out["TotalPages"] > 0,
        df_out["TotalDuration"] / total_pages_safe,
        0.0
    )

    # Ratio of product-related page views
    df_out["ProductPageShare"] = np.where(
        df_out["TotalPages"] > 0,
        df_out["ProductRelated"] / total_pages_safe,
        0.0
    )

    # Ratio of duration spent on product pages
    df_out["ProductDurationShare"] = np.where(
        df_out["TotalDuration"] > 0,
        df_out["ProductRelated_Duration"] / total_duration_safe,
        0.0
    )

    # Difference between exit rate and bounce rate (behavioral engagement spread)
    df_out["ExitBounceGap"] = df_out["ExitRates"].fillna(0) - df_out["BounceRates"].fillna(0)

    # Normalize categorical columns to string for uniform encoding
    for col in CATEGORICAL_FEATURES:
        if col in df_out.columns:
            df_out[col] = df_out[col].astype(str)

    return df_out


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom Scikit-Learn transformer to integrate feature engineering into pipelines.
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return add_engineered_features(X)
        elif isinstance(X, dict):
            return add_engineered_features(pd.DataFrame([X]))
        else:
            return add_engineered_features(pd.DataFrame(X))


def build_preprocessor() -> ColumnTransformer:
    """
    Builds the ColumnTransformer for numerical scaling and categorical one-hot encoding.
    """
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, ALL_NUMERICAL_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor
