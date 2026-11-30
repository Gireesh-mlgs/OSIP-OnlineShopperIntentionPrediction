"""
OSPI Preprocessing Module
Constructs Scikit-Learn ColumnTransformer and Pipeline objects to guarantee
zero data leakage between train, test, and inference stages.
"""

from typing import List, Any
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.config import ALL_NUMERICAL_FEATURES, CATEGORICAL_FEATURES
from src.feature_engineering import FeatureEngineer


def build_preprocessor() -> ColumnTransformer:
    """
    Constructs the Scikit-Learn ColumnTransformer:
    - Numerical Branch: Median Imputation + StandardScaler (z = (x - μ) / σ)
    - Categorical Branch: Most Frequent Imputation + OneHotEncoder (handle_unknown='ignore')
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


def build_model_pipeline(classifier: Any) -> Pipeline:
    """
    Assembles the complete end-to-end pipeline:
    1. Feature Engineering (adds 6 behavioral velocity features)
    2. Preprocessor (imputation, scaling, one-hot encoding)
    3. Classification Estimator
    """
    return Pipeline([
        ("feature_engineer", FeatureEngineer()),
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier),
    ])


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """
    Extracts human-readable feature names from the fitted preprocessor
    for feature importance inspection and explainability reports.
    """
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    return ALL_NUMERICAL_FEATURES + cat_feature_names
