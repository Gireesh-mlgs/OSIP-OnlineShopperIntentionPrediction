"""
OSPI Domain Feature Engineering Module
Computes behavioral velocity, concentration ratios, and abandonment hazard spreads.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from typing import Union, Dict, Any

from src.config import CATEGORICAL_FEATURES, ENGINEERED_NUMERICAL_FEATURES


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes domain-specific engineered features safely.
    
    1. TotalPages = Administrative + Informational + ProductRelated
    2. TotalDuration = Administrative_Duration + Informational_Duration + ProductRelated_Duration
    3. AvgTimePerPage = TotalDuration / TotalPages (0 if TotalPages == 0)
    4. ProductPageShare = (ProductRelated / TotalPages) * 100 (0 if TotalPages == 0)
    5. ProductDurationShare = (ProductRelated_Duration / TotalDuration) * 100 (0 if TotalDuration == 0)
    6. ExitBounceGap = ExitRates - BounceRates

    Handles missing values, empty inputs, zero denominators, and infinite values cleanly.
    """
    if df is None or len(df) == 0:
        return pd.DataFrame()

    df_out = df.copy()

    # Fill numerical raw features with zero for calculation if missing
    admin = df_out.get("Administrative", pd.Series(0, index=df_out.index)).fillna(0).astype(float)
    admin_dur = df_out.get("Administrative_Duration", pd.Series(0.0, index=df_out.index)).fillna(0.0).astype(float)
    info = df_out.get("Informational", pd.Series(0, index=df_out.index)).fillna(0).astype(float)
    info_dur = df_out.get("Informational_Duration", pd.Series(0.0, index=df_out.index)).fillna(0.0).astype(float)
    prod = df_out.get("ProductRelated", pd.Series(0, index=df_out.index)).fillna(0).astype(float)
    prod_dur = df_out.get("ProductRelated_Duration", pd.Series(0.0, index=df_out.index)).fillna(0.0).astype(float)
    exit_rates = df_out.get("ExitRates", pd.Series(0.0, index=df_out.index)).fillna(0.0).astype(float)
    bounce_rates = df_out.get("BounceRates", pd.Series(0.0, index=df_out.index)).fillna(0.0).astype(float)

    # 1. TotalPages (Composite volume metric)
    total_pages = admin + info + prod
    df_out["TotalPages"] = total_pages

    # 2. TotalDuration (Total attention in seconds)
    total_duration = admin_dur + info_dur + prod_dur
    df_out["TotalDuration"] = total_duration

    # Safe division helpers avoiding divide-by-zero warnings
    total_pages_safe = np.where(total_pages > 0, total_pages, 1.0)
    total_duration_safe = np.where(total_duration > 0, total_duration, 1.0)

    # 3. AvgTimePerPage (Reading velocity / dwell per page)
    df_out["AvgTimePerPage"] = np.where(
        total_pages > 0,
        total_duration / total_pages_safe,
        0.0
    )

    # 4. ProductPageShare (% of pages in product catalog)
    df_out["ProductPageShare"] = np.where(
        total_pages > 0,
        (prod / total_pages_safe) * 100.0,
        0.0
    )

    # 5. ProductDurationShare (% of dwell time spent browsing products)
    df_out["ProductDurationShare"] = np.where(
        total_duration > 0,
        (prod_dur / total_duration_safe) * 100.0,
        0.0
    )

    # 6. ExitBounceGap (Abandonment hazard differential)
    df_out["ExitBounceGap"] = exit_rates - bounce_rates

    # Ensure no NaN or Inf in engineered columns
    for col in ENGINEERED_NUMERICAL_FEATURES:
        df_out[col] = df_out[col].replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # Normalize categorical columns to string representations
    for col in CATEGORICAL_FEATURES:
        if col in df_out.columns:
            df_out[col] = df_out[col].astype(str)

    return df_out


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Scikit-Learn Transformer for modular integration into Pipeline and ColumnTransformer.
    Applies add_engineered_features during fit/transform without data leakage.
    """

    def __init__(self):
        pass

    def fit(self, X: Union[pd.DataFrame, Dict[str, Any], np.ndarray], y=None):
        return self

    def transform(self, X: Union[pd.DataFrame, Dict[str, Any], np.ndarray]) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return add_engineered_features(X)
        elif isinstance(X, dict):
            return add_engineered_features(pd.DataFrame([X]))
        else:
            return add_engineered_features(pd.DataFrame(X))
