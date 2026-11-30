import os
import json
import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib

from preprocessing import (
    FeatureEngineer,
    build_preprocessor,
    ALL_NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    add_engineered_features,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATASET_PATH = os.path.join(DATA_DIR, "online_shoppers_intention.csv")

app = FastAPI(
    title="Online Shopper Purchase Intention API",
    description="Interactive ML API for predicting e-commerce shopper purchase behavior.",
    version="1.0.0",
)

# Enable CORS for Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage for loaded models and artifacts
MODELS_CACHE: Dict[str, Any] = {}
METRICS_CACHE: Dict[str, Any] = {}
EDA_CACHE: Dict[str, Any] = {}
FEATURE_IMP_CACHE: Dict[str, Any] = {}
RAW_DATA_CACHE: Optional[pd.DataFrame] = None


def load_artifacts():
    global MODELS_CACHE, METRICS_CACHE, EDA_CACHE, FEATURE_IMP_CACHE, RAW_DATA_CACHE

    # Load metrics
    metrics_path = os.path.join(MODELS_DIR, "model_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            METRICS_CACHE = json.load(f)

    # Load EDA stats
    eda_path = os.path.join(MODELS_DIR, "eda_stats.json")
    if os.path.exists(eda_path):
        with open(eda_path, "r") as f:
            EDA_CACHE = json.load(f)

    # Load Feature Importance
    fi_path = os.path.join(MODELS_DIR, "feature_importance.json")
    if os.path.exists(fi_path):
        with open(fi_path, "r") as f:
            FEATURE_IMP_CACHE = json.load(f)

    # Load trained ML model pipelines
    model_files = {
        "logistic_regression": "logistic_regression.joblib",
        "knn": "knn.joblib",
        "decision_tree": "decision_tree.joblib",
        "random_forest": "random_forest.joblib",
        "svm": "svm.joblib",
    }
    for key, filename in model_files.items():
        path = os.path.join(MODELS_DIR, filename)
        if os.path.exists(path):
            try:
                MODELS_CACHE[key] = joblib.load(path)
                print(f"[OK] Loaded model pipeline: {key}")
            except Exception as e:
                print(f"[!] Error loading model {key}: {e}")

    # Load raw dataset for dataset explorer
    if os.path.exists(DATASET_PATH):
        try:
            df = pd.read_csv(DATASET_PATH)
            # Normalize boolean columns for clean JSON serialization
            if "Revenue" in df.columns:
                if df["Revenue"].dtype == object:
                    df["Revenue"] = df["Revenue"].astype(str).str.lower().isin(["true", "1", "yes"])
                else:
                    df["Revenue"] = df["Revenue"].astype(bool)
            if "Weekend" in df.columns:
                if df["Weekend"].dtype == object:
                    df["Weekend"] = df["Weekend"].astype(str).str.lower().isin(["true", "1", "yes"])
                else:
                    df["Weekend"] = df["Weekend"].astype(bool)
            RAW_DATA_CACHE = df
            print(f"[OK] Loaded dataset cache with {len(df):,} rows.")
        except Exception as e:
            print(f"[!] Error loading dataset: {e}")


@app.on_event("startup")
def startup_event():
    load_artifacts()


class PredictionRequest(BaseModel):
    Administrative: int = Field(..., ge=0, description="Number of administrative pages visited")
    Administrative_Duration: float = Field(..., ge=0, description="Total time spent on administrative pages (seconds)")
    Informational: int = Field(..., ge=0, description="Number of informational pages visited")
    Informational_Duration: float = Field(..., ge=0, description="Total time spent on informational pages (seconds)")
    ProductRelated: int = Field(..., ge=0, description="Number of product-related pages visited")
    ProductRelated_Duration: float = Field(..., ge=0, description="Total time spent on product-related pages (seconds)")
    BounceRates: float = Field(..., ge=0.0, le=1.0, description="Bounce rate percentage of visited pages (0.0 - 1.0)")
    ExitRates: float = Field(..., ge=0.0, le=1.0, description="Exit rate percentage of visited pages (0.0 - 1.0)")
    PageValues: float = Field(..., ge=0.0, description="Average PageValue score of pages visited")
    SpecialDay: float = Field(..., ge=0.0, le=1.0, description="Closeness of visiting time to a special day (0.0 - 1.0)")
    Month: str = Field("May", description="Month of the session (e.g. Feb, Mar, May, June, Jul, Aug, Sep, Oct, Nov, Dec)")
    OperatingSystems: int = Field(2, description="Operating system ID (1-8)")
    Browser: int = Field(2, description="Browser ID (1-13)")
    Region: int = Field(1, description="Region ID (1-9)")
    TrafficType: int = Field(2, description="Traffic source ID (1-20)")
    VisitorType: str = Field("Returning_Visitor", description="Visitor type: Returning_Visitor, New_Visitor, Other")
    Weekend: bool = Field(False, description="Whether session occurred on a weekend")
    model: Optional[str] = Field("random_forest", description="Model algorithm to use")


@app.get("/api/health")
def get_health():
    return {
        "status": "healthy",
        "service": "Online Shopper Purchase Intention API",
        "loaded_models": list(MODELS_CACHE.keys()),
        "dataset_loaded": RAW_DATA_CACHE is not None,
    }


@app.get("/api/stats")
def get_stats():
    """Returns top-level KPIs for dashboard overview."""
    if not EDA_CACHE:
        load_artifacts()

    summary = EDA_CACHE.get("summary", {})
    best_model = METRICS_CACHE.get("best_model_name", "Random Forest")
    best_auc = METRICS_CACHE.get("best_roc_auc", 0.925)

    return {
        "totalSessions": summary.get("totalSessions", 12330),
        "purchaseSessions": summary.get("purchaseSessions", 1908),
        "nonPurchaseSessions": summary.get("nonPurchaseSessions", 10422),
        "conversionRate": summary.get("conversionRate", 15.47),
        "bestModel": best_model,
        "bestRocAuc": best_auc,
        "purchaseDistribution": EDA_CACHE.get("purchaseDistribution", []),
        "visitorStats": EDA_CACHE.get("visitorStats", []),
        "monthStats": EDA_CACHE.get("monthStats", []),
        "topFeatures": FEATURE_IMP_CACHE.get("top_features", [])[:8],
    }


@app.get("/api/models")
def get_models():
    """Returns performance metrics and comparisons for all 5 trained models."""
    if not METRICS_CACHE:
        load_artifacts()
    return METRICS_CACHE


@app.get("/api/eda")
def get_eda():
    """Returns exploratory data analysis metrics, distributions, and dataset-grounded explanations."""
    if not EDA_CACHE:
        load_artifacts()
    return EDA_CACHE


@app.get("/api/feature-importance")
def get_feature_importance():
    """Returns Random Forest feature importance rankings and descriptions."""
    if not FEATURE_IMP_CACHE:
        load_artifacts()
    return FEATURE_IMP_CACHE


@app.get("/api/dataset")
def get_dataset(
    page: int = Query(1, ge=1),
    page_size: int = Query(15, ge=5, le=100),
    search: Optional[str] = None,
    revenue: Optional[str] = Query("all", description="all, purchase, no_purchase"),
    visitor_type: Optional[str] = Query("all"),
    month: Optional[str] = Query("all"),
    sort_by: Optional[str] = Query("PageValues"),
    sort_order: Optional[str] = Query("desc", pattern="^(asc|desc)$"),
):
    """
    Paginated, searchable, filterable dataset endpoint for the Dataset Explorer.
    """
    global RAW_DATA_CACHE
    if RAW_DATA_CACHE is None:
        load_artifacts()

    if RAW_DATA_CACHE is None:
        raise HTTPException(status_code=503, detail="Dataset not available")

    df = RAW_DATA_CACHE.copy()

    # Apply filters
    if revenue == "purchase":
        df = df[df["Revenue"] == True]
    elif revenue == "no_purchase":
        df = df[df["Revenue"] == False]

    if visitor_type and visitor_type != "all":
        df = df[df["VisitorType"].str.lower() == visitor_type.lower().replace(" ", "_")]

    if month and month != "all":
        df = df[df["Month"].str.lower() == month.lower()]

    # Search filter across string/numeric attributes
    if search:
        search_lower = search.strip().lower()
        search_mask = (
            df["Month"].astype(str).str.lower().str.contains(search_lower)
            | df["VisitorType"].astype(str).str.lower().str.contains(search_lower)
            | df["TrafficType"].astype(str).str.contains(search_lower)
            | df["Region"].astype(str).str.contains(search_lower)
        )
        df = df[search_mask]

    # Sorting
    if sort_by and sort_by in df.columns:
        ascending = (sort_order == "asc")
        df = df.sort_values(by=sort_by, ascending=ascending)

    total_filtered_rows = len(df)
    total_pages = max(1, (total_filtered_rows + page_size - 1) // page_size)

    # Slice for current page
    start_idx = (page - 1) * page_size
    end_idx = start_idx + page_size
    page_df = df.iloc[start_idx:end_idx]

    # Format records for JSON response
    records = page_df.to_dict(orient="records")

    return {
        "page": page,
        "pageSize": page_size,
        "totalRows": len(RAW_DATA_CACHE),
        "totalFilteredRows": total_filtered_rows,
        "totalPages": total_pages,
        "columns": list(df.columns),
        "data": records,
        "summary": {
            "totalSessions": len(RAW_DATA_CACHE),
            "columns": len(df.columns),
            "purchaseSessions": int((RAW_DATA_CACHE["Revenue"] == True).sum()),
            "nonPurchaseSessions": int((RAW_DATA_CACHE["Revenue"] == False).sum()),
        },
    }


@app.post("/api/predict")
def predict_purchase(request: PredictionRequest):
    """
    Receives session metrics, applies real-time feature engineering, and generates purchase prediction.
    """
    model_key = request.model or "random_forest"
    if model_key not in MODELS_CACHE:
        # Fallback to any available model
        if "random_forest" in MODELS_CACHE:
            model_key = "random_forest"
        elif len(MODELS_CACHE) > 0:
            model_key = list(MODELS_CACHE.keys())[0]
        else:
            raise HTTPException(status_code=503, detail="No trained models are loaded.")

    pipeline = MODELS_CACHE[model_key]

    # Create input DataFrame
    input_data = {
        "Administrative": request.Administrative,
        "Administrative_Duration": request.Administrative_Duration,
        "Informational": request.Informational,
        "Informational_Duration": request.Informational_Duration,
        "ProductRelated": request.ProductRelated,
        "ProductRelated_Duration": request.ProductRelated_Duration,
        "BounceRates": request.BounceRates,
        "ExitRates": request.ExitRates,
        "PageValues": request.PageValues,
        "SpecialDay": request.SpecialDay,
        "Month": request.Month,
        "OperatingSystems": request.OperatingSystems,
        "Browser": request.Browser,
        "Region": request.Region,
        "TrafficType": request.TrafficType,
        "VisitorType": request.VisitorType,
        "Weekend": request.Weekend,
    }

    df_raw = pd.DataFrame([input_data])
    df_engineered = add_engineered_features(df_raw)

    # Make prediction
    try:
        prediction_class = int(pipeline.predict(df_raw)[0])
        probabilities = pipeline.predict_proba(df_raw)[0]
        purchase_probability = float(probabilities[1])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

    risk_score = round(purchase_probability * 100, 1)

    # Intent / Risk category mapping
    if risk_score >= 80:
        risk_category = "Very High"
        intent_summary = "Extremely high purchase readiness. The visitor is highly likely to convert."
    elif risk_score >= 60:
        risk_category = "High"
        intent_summary = "Strong purchase intent. The session displays strong buying signals."
    elif risk_score >= 30:
        risk_category = "Medium"
        intent_summary = "Moderate interest. Targeted incentives could nudge the visitor to checkout."
    else:
        risk_category = "Low"
        intent_summary = "Low intent. The visitor is casually browsing or at high risk of exiting without purchasing."

    prediction_label = "Purchase" if prediction_class == 1 else "No Purchase"
    model_display_names = {
        "logistic_regression": "Logistic Regression",
        "knn": "k-Nearest Neighbors",
        "decision_tree": "Decision Tree",
        "random_forest": "Random Forest",
        "svm": "Support Vector Machine",
    }

    # Extract engineered feature values for client display
    engineered_values = {
        "TotalPages": int(df_engineered["TotalPages"].iloc[0]),
        "TotalDuration": round(float(df_engineered["TotalDuration"].iloc[0]), 1),
        "AvgTimePerPage": round(float(df_engineered["AvgTimePerPage"].iloc[0]), 2),
        "ProductPageShare": round(float(df_engineered["ProductPageShare"].iloc[0]) * 100, 1),
        "ProductDurationShare": round(float(df_engineered["ProductDurationShare"].iloc[0]) * 100, 1),
        "ExitBounceGap": round(float(df_engineered["ExitBounceGap"].iloc[0]), 4),
    }

    # Key driver breakdown for explainability
    key_factors = []
    if request.PageValues > 10:
        key_factors.append({"factor": "High Page Value", "impact": "positive", "detail": f"PageValue of {request.PageValues} indicates strong engagement with revenue-generating pages."})
    elif request.PageValues == 0:
        key_factors.append({"factor": "Zero Page Value", "impact": "negative", "detail": "User has not browsed any high-value transactional pages."})

    if request.ExitRates < 0.03:
        key_factors.append({"factor": "Low Exit Rate", "impact": "positive", "detail": f"Exit rate of {request.ExitRates*100:.1f}% indicates sustained visitor interest."})
    elif request.ExitRates > 0.08:
        key_factors.append({"factor": "Elevated Exit Rate", "impact": "negative", "detail": f"Exit rate of {request.ExitRates*100:.1f}% increases session drop-off likelihood."})

    if engineered_values["ProductDurationShare"] > 70:
        key_factors.append({"factor": "High Product Focus", "impact": "positive", "detail": f"{engineered_values['ProductDurationShare']}% of time focused on product catalog."})

    if request.VisitorType == "New_Visitor":
        key_factors.append({"factor": "New Visitor Campaign", "impact": "positive", "detail": "New visitors statistically have higher immediate conversion velocity."})

    return {
        "prediction": prediction_class,
        "prediction_label": prediction_label,
        "probability": round(purchase_probability, 4),
        "risk_score": risk_score,
        "risk_category": risk_category,
        "intent_summary": intent_summary,
        "model": model_display_names.get(model_key, model_key),
        "model_key": model_key,
        "confidence": "High" if (risk_score > 70 or risk_score < 30) else "Moderate",
        "engineered_features": engineered_values,
        "key_factors": key_factors,
    }
