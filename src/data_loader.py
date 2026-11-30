"""
OSPI Data Loader Module
Handles dataset discovery, integrity verification, automated fallback downloading,
schema validation, target normalization, and reproducible stratified splitting.
"""

import io
import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_DIR,
    DATASET_CANDIDATE_PATHS,
    PRIMARY_DATASET_NAME,
    UCI_DOWNLOAD_URLS,
    ALL_RAW_FEATURES,
    TARGET_COLUMN,
    RANDOM_SEED,
    TEST_SIZE,
)


def find_dataset_path() -> Optional[Path]:
    """Scans configured candidate paths for the UCI dataset CSV."""
    for path in DATASET_CANDIDATE_PATHS:
        if path.exists() and path.is_file() and path.stat().st_size > 1000:
            return path
    return None


def download_uci_dataset(target_path: Optional[Path] = None) -> Path:
    """
    Downloads the UCI dataset from public mirrors if missing locally.
    Raises RuntimeError if offline or all mirrors fail.
    """
    dest = target_path or (DATA_DIR / PRIMARY_DATASET_NAME)
    dest.parent.mkdir(parents=True, exist_ok=True)

    print(f"[*] Attempting automated download of UCI dataset to: {dest}")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) OSPI/2.0"}

    for url in UCI_DOWNLOAD_URLS:
        try:
            print(f"[*] Connecting to mirror: {url}")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=25) as response:
                content = response.read()
                if url.endswith(".zip"):
                    with zipfile.ZipFile(io.BytesIO(content)) as z:
                        csv_candidates = [n for n in z.namelist() if n.endswith(".csv")]
                        if csv_candidates:
                            with open(dest, "wb") as f:
                                f.write(z.read(csv_candidates[0]))
                            print(f"[OK] Extracted {csv_candidates[0]} to {dest}")
                            return dest
                else:
                    with open(dest, "wb") as f:
                        f.write(content)
                    print(f"[OK] Successfully downloaded dataset to {dest}")
                    return dest
        except Exception as err:
            print(f"[!] Warning: Mirror failed ({url}): {err}")

    raise RuntimeError(
        "Could not download dataset from any mirror.\n"
        "Please manually place 'online_shoppers.csv' in the 'data/' directory.\n"
        "Dataset URL: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset"
    )


def validate_dataset_schema(df: pd.DataFrame, require_target: bool = True) -> None:
    """
    Strictly verifies that required features and target are present and valid.
    Raises ValueError with explicit diagnostics on failure.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Input dataset must be a valid pandas DataFrame.")

    if len(df) == 0:
        raise ValueError("Dataset is empty (0 records).")

    missing_features = [f for f in ALL_RAW_FEATURES if f not in df.columns]
    if missing_features:
        raise ValueError(
            f"Dataset schema mismatch! Missing required feature columns ({len(missing_features)}): "
            f"{missing_features}"
        )

    if require_target and TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' is missing from the dataset. "
            f"Available columns: {list(df.columns)}"
        )


def load_dataset(dataset_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Loads, cleans, and standardizes the UCI dataset.
    Normalizes boolean and integer representations for Revenue and Weekend.
    """
    path = dataset_path or find_dataset_path()
    if path is None:
        path = download_uci_dataset()

    df = pd.read_csv(path)
    validate_dataset_schema(df, require_target=True)

    # Standardize Target Column (Revenue) -> bool
    if df[TARGET_COLUMN].dtype == object:
        df[TARGET_COLUMN] = (
            df[TARGET_COLUMN].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "t"])
        )
    else:
        df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(bool)

    # Standardize Weekend Column -> bool
    if "Weekend" in df.columns:
        if df["Weekend"].dtype == object:
            df["Weekend"] = (
                df["Weekend"].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "t"])
            )
        else:
            df["Weekend"] = df["Weekend"].astype(bool)

    return df


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Generates an executive statistical summary of the raw dataset."""
    total = len(df)
    purchases = int(df[TARGET_COLUMN].sum())
    non_purchases = total - purchases
    conversion_rate = (purchases / total * 100.0) if total > 0 else 0.0

    return {
        "total_sessions": total,
        "purchases": purchases,
        "non_purchases": non_purchases,
        "conversion_rate_pct": round(conversion_rate, 2),
        "imbalance_ratio": round(non_purchases / purchases, 2) if purchases > 0 else 0.0,
        "feature_count": df.shape[1] - 1,
    }


def get_train_test_data(
    df: Optional[pd.DataFrame] = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Performs stratified train/test split.
    Guarantees consistent class proportion (84.5% / 15.5%) across splits.
    """
    if df is None:
        df = load_dataset()

    X = df[ALL_RAW_FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test
