"""
OSPI Configuration Module
Defines directory paths, feature schemas, model configurations, and validation bounds.
"""

from pathlib import Path
from typing import List, Dict, Any

# Base Directory Resolution
SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

# Ensure runtime directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Dataset file candidates
PRIMARY_DATASET_NAME = "online_shoppers.csv"
DATASET_CANDIDATE_PATHS = [
    DATA_DIR / "online_shoppers.csv",
    DATA_DIR / "online_shoppers_intention.csv",
    ROOT_DIR / "backend" / "data" / "online_shoppers_intention.csv",
]

UCI_DOWNLOAD_URLS = [
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/online_shoppers_intention.csv",
    "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00468/online_shoppers_intention.csv",
]

# Raw Features Schema
NUMERICAL_RAW_FEATURES: List[str] = [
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

CATEGORICAL_FEATURES: List[str] = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

ALL_RAW_FEATURES: List[str] = NUMERICAL_RAW_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "Revenue"

# Engineered Features Schema
ENGINEERED_NUMERICAL_FEATURES: List[str] = [
    "TotalPages",
    "TotalDuration",
    "AvgTimePerPage",
    "ProductPageShare",
    "ProductDurationShare",
    "ExitBounceGap",
]

ALL_NUMERICAL_FEATURES: List[str] = NUMERICAL_RAW_FEATURES + ENGINEERED_NUMERICAL_FEATURES

# Permitted Categorical Domains for Input Validation
VALID_MONTHS: List[str] = [
    "Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

VALID_VISITOR_TYPES: List[str] = [
    "Returning_Visitor",
    "New_Visitor",
    "Other",
]

# Numeric Validation Bounds
NUMERIC_BOUNDS: Dict[str, Dict[str, float]] = {
    "Administrative": {"min": 0, "max": 100},
    "Administrative_Duration": {"min": 0.0, "max": 10000.0},
    "Informational": {"min": 0, "max": 100},
    "Informational_Duration": {"min": 0.0, "max": 10000.0},
    "ProductRelated": {"min": 0, "max": 1000},
    "ProductRelated_Duration": {"min": 0.0, "max": 100000.0},
    "BounceRates": {"min": 0.0, "max": 1.0},
    "ExitRates": {"min": 0.0, "max": 1.0},
    "PageValues": {"min": 0.0, "max": 1000.0},
    "SpecialDay": {"min": 0.0, "max": 1.0},
    "OperatingSystems": {"min": 1, "max": 20},
    "Browser": {"min": 1, "max": 20},
    "Region": {"min": 1, "max": 20},
    "TrafficType": {"min": 1, "max": 30},
}

# Experiment / Split Config
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.20
PRIMARY_RANKING_METRIC: str = "roc_auc"
SECONDARY_RANKING_METRIC: str = "f1"

# Standard Presets for Quick Testing & Demonstrations
SAMPLE_PRESETS: Dict[str, Dict[str, Any]] = {
    "high_intent_shopper": {
        "name": "High-Intent Buyer (November Cyber Week)",
        "description": "Engaged customer with 24 product pages, $28.50 page value, low exit rates.",
        "features": {
            "Administrative": 3,
            "Administrative_Duration": 85.0,
            "Informational": 1,
            "Informational_Duration": 30.0,
            "ProductRelated": 24,
            "ProductRelated_Duration": 1250.0,
            "BounceRates": 0.002,
            "ExitRates": 0.015,
            "PageValues": 28.5,
            "SpecialDay": 0.0,
            "Month": "Nov",
            "OperatingSystems": 2,
            "Browser": 2,
            "Region": 1,
            "TrafficType": 2,
            "VisitorType": "Returning_Visitor",
            "Weekend": True,
        },
    },
    "casual_window_shopper": {
        "name": "Casual Window Shopper (May Spring Browsing)",
        "description": "Casual visitor browsing items with zero page value and high exit rate.",
        "features": {
            "Administrative": 0,
            "Administrative_Duration": 0.0,
            "Informational": 0,
            "Informational_Duration": 0.0,
            "ProductRelated": 8,
            "ProductRelated_Duration": 180.0,
            "BounceRates": 0.05,
            "ExitRates": 0.08,
            "PageValues": 0.0,
            "SpecialDay": 0.0,
            "Month": "May",
            "OperatingSystems": 1,
            "Browser": 1,
            "Region": 3,
            "TrafficType": 1,
            "VisitorType": "Returning_Visitor",
            "Weekend": False,
        },
    },
    "immediate_bounce": {
        "name": "Immediate Bounce Session",
        "description": "Visitor who landed on 1 product page and bounced immediately (100% bounce rate).",
        "features": {
            "Administrative": 0,
            "Administrative_Duration": 0.0,
            "Informational": 0,
            "Informational_Duration": 0.0,
            "ProductRelated": 1,
            "ProductRelated_Duration": 0.0,
            "BounceRates": 0.20,
            "ExitRates": 0.20,
            "PageValues": 0.0,
            "SpecialDay": 0.0,
            "Month": "Mar",
            "OperatingSystems": 2,
            "Browser": 2,
            "Region": 1,
            "TrafficType": 3,
            "VisitorType": "Returning_Visitor",
            "Weekend": False,
        },
    },
}
