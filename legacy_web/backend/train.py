import os
import json
import zipfile
import io
import urllib.request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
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

UCI_URLS = [
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/online_shoppers_intention.csv",
    "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00468/online_shoppers_intention.csv",
]


def ensure_dataset():
    """Downloads the UCI Online Shoppers Purchasing Intention dataset if not present."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(DATASET_PATH) and os.path.getsize(DATASET_PATH) > 1000:
        print(f"[OK] Dataset found at {DATASET_PATH}")
        return

    print("[*] Downloading UCI Online Shoppers Purchasing Intention dataset...")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    # Try raw CSV mirrors first
    for url in UCI_URLS:
        try:
            print(f"[*] Attempting download from: {url}")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as response:
                content = response.read()
                if url.endswith(".zip"):
                    with zipfile.ZipFile(io.BytesIO(content)) as z:
                        csv_names = [n for n in z.namelist() if n.endswith(".csv")]
                        if csv_names:
                            with open(DATASET_PATH, "wb") as f:
                                f.write(z.read(csv_names[0]))
                            print(f"[✓] Extracted {csv_names[0]} to {DATASET_PATH}")
                            return
                else:
                    with open(DATASET_PATH, "wb") as f:
                        f.write(content)
                    print(f"[✓] Saved dataset to {DATASET_PATH}")
                    return
        except Exception as e:
            print(f"[!] Warning: Failed to download from {url}: {e}")

    if not os.path.exists(DATASET_PATH):
        raise RuntimeError("Failed to download UCI dataset from all sources. Please check internet connection.")


def calculate_eda_and_stats(df: pd.DataFrame):
    """
    Computes real dataset-grounded EDA analytics and explanations.
    """
    total_sessions = len(df)
    purchase_sessions = int((df["Revenue"] == True).sum() + (df["Revenue"] == 1).sum())
    # Handle boolean or int representation
    y_binary = df["Revenue"].astype(int)
    purchase_sessions = int(y_binary.sum())
    non_purchase_sessions = total_sessions - purchase_sessions
    conversion_rate = round((purchase_sessions / total_sessions) * 100, 2)

    # 1. Purchase Distribution
    purchase_dist = [
        {"name": "No Purchase", "count": non_purchase_sessions, "percentage": round((non_purchase_sessions / total_sessions) * 100, 1)},
        {"name": "Purchase", "count": purchase_sessions, "percentage": conversion_rate},
    ]

    # 2. Purchase Rate by Visitor Type
    visitor_stats = []
    for vtype, group in df.groupby("VisitorType"):
        v_total = len(group)
        v_purchases = int(group["Revenue"].astype(int).sum())
        v_rate = round((v_purchases / v_total) * 100, 2) if v_total > 0 else 0
        visitor_stats.append({
            "visitorType": str(vtype).replace("_", " "),
            "totalSessions": v_total,
            "purchaseSessions": v_purchases,
            "conversionRate": v_rate,
        })
    visitor_stats.sort(key=lambda x: x["conversionRate"], reverse=True)

    # 3. Purchase Rate by Month (order chronologically)
    month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    month_stats = []
    for month in month_order:
        group = df[df["Month"] == month]
        m_total = len(group)
        if m_total > 0:
            m_purchases = int(group["Revenue"].astype(int).sum())
            m_rate = round((m_purchases / m_total) * 100, 2)
            month_stats.append({
                "month": month,
                "totalSessions": m_total,
                "purchaseSessions": m_purchases,
                "conversionRate": m_rate,
            })

    # 4. Weekend vs Purchase
    weekend_stats = []
    for wknd_val in [False, True]:
        group = df[df["Weekend"] == wknd_val]
        w_total = len(group)
        w_purchases = int(group["Revenue"].astype(int).sum())
        w_rate = round((w_purchases / w_total) * 100, 2) if w_total > 0 else 0
        weekend_stats.append({
            "weekend": "Weekend" if wknd_val else "Weekday",
            "totalSessions": w_total,
            "purchaseSessions": w_purchases,
            "conversionRate": w_rate,
        })

    # 5. Continuous metric comparisons by purchase outcome
    def get_metric_comparison(col):
        no_purch = df[df["Revenue"].astype(int) == 0][col].dropna()
        purch = df[df["Revenue"].astype(int) == 1][col].dropna()
        return {
            "noPurchaseMean": round(float(no_purch.mean()), 3),
            "noPurchaseMedian": round(float(no_purch.median()), 3),
            "purchaseMean": round(float(purch.mean()), 3),
            "purchaseMedian": round(float(purch.median()), 3),
        }

    page_values_comp = get_metric_comparison("PageValues")
    exit_rates_comp = get_metric_comparison("ExitRates")
    bounce_rates_comp = get_metric_comparison("BounceRates")
    product_duration_comp = get_metric_comparison("ProductRelated_Duration")

    # Binned analysis for PageValues, ExitRates, BounceRates, ProductRelated_Duration
    def bin_feature(col, bins, labels):
        df_binned = df.copy()
        df_binned["bin"] = pd.cut(df_binned[col], bins=bins, labels=labels, include_lowest=True)
        res = []
        for b, group in df_binned.groupby("bin", observed=False):
            t = len(group)
            p = int(group["Revenue"].astype(int).sum())
            r = round((p / t) * 100, 2) if t > 0 else 0
            res.append({"range": str(b), "total": t, "purchases": p, "conversionRate": r})
        return res

    pv_bins = [0, 0.0001, 10, 30, 100, 400]
    pv_labels = ["0", "0.1-10", "10-30", "30-100", "100+"]
    page_values_binned = bin_feature("PageValues", pv_bins, pv_labels)

    exit_bins = [0, 0.02, 0.05, 0.10, 0.20]
    exit_labels = ["0-2%", "2-5%", "5-10%", "10-20%"]
    exit_rates_binned = bin_feature("ExitRates", exit_bins, exit_labels)

    bounce_bins = [0, 0.01, 0.05, 0.10, 0.20]
    bounce_labels = ["0-1%", "1-5%", "5-10%", "10-20%"]
    bounce_rates_binned = bin_feature("BounceRates", bounce_bins, bounce_labels)

    prod_dur_bins = [0, 60, 300, 900, 1800, 70000]
    prod_dur_labels = ["< 1 min", "1-5 mins", "5-15 mins", "15-30 mins", "30+ mins"]
    product_duration_binned = bin_feature("ProductRelated_Duration", prod_dur_bins, prod_dur_labels)

    # Statistical explanations derived from real dataset numbers
    explanations = {
        "purchaseDistribution": f"The dataset exhibits significant class imbalance: only {conversion_rate}% ({purchase_sessions:,} sessions) resulted in a purchase, while {100 - conversion_rate}% ({non_purchase_sessions:,} sessions) did not. This necessitates class-weighted loss functions during training.",
        "pageValues": f"Page Value is the strongest predictor of purchase intent. Sessions resulting in a purchase have a mean Page Value of {page_values_comp['purchaseMean']} vs only {page_values_comp['noPurchaseMean']} for non-purchasing sessions. When Page Value is > 0, conversion rates jump drastically.",
        "exitRates": f"Lower exit rates correlate with higher purchase propensity. Non-purchasing sessions average an exit rate of {exit_rates_comp['noPurchaseMean']*100:.2f}% compared to {exit_rates_comp['purchaseMean']*100:.2f}% for purchasing sessions, indicating engaged users stay longer.",
        "bounceRates": f"Purchasing sessions have nearly zero bounce rates (mean: {bounce_rates_comp['purchaseMean']*100:.2f}%) compared to non-purchasing sessions (mean: {bounce_rates_comp['noPurchaseMean']*100:.2f}%). Visitors who purchase navigate through multiple funnel steps.",
        "productDuration": f"Visitors who end up buying spend substantially more time on product-related pages (mean {product_duration_comp['purchaseMean']:.1f}s / {product_duration_comp['purchaseMean']/60:.1f} mins) versus non-buyers (mean {product_duration_comp['noPurchaseMean']:.1f}s / {product_duration_comp['noPurchaseMean']/60:.1f} mins).",
        "visitorType": f"New Visitors demonstrate a higher conversion rate ({visitor_stats[0]['conversionRate']}%) compared to Returning Visitors ({visitor_stats[1]['conversionRate'] if len(visitor_stats)>1 else 0}%), likely due to intent-driven acquisition campaigns.",
        "month": f"November exhibits both the highest volume and one of the highest conversion rates ({next((m['conversionRate'] for m in month_stats if m['month']=='Nov'), 0)}%), driven by major e-commerce shopping events (Black Friday / Cyber Week).",
        "weekend": f"Weekend browsing sessions show a conversion rate of {next((w['conversionRate'] for w in weekend_stats if w['weekend']=='Weekend'), 0)}% compared to {next((w['conversionRate'] for w in weekend_stats if w['weekend']=='Weekday'), 0)}% on weekdays, showing slightly increased purchase readiness during leisure hours.",
    }

    eda_payload = {
        "summary": {
            "totalSessions": total_sessions,
            "purchaseSessions": purchase_sessions,
            "nonPurchaseSessions": non_purchase_sessions,
            "conversionRate": conversion_rate,
            "columnsCount": df.shape[1],
        },
        "purchaseDistribution": purchase_dist,
        "visitorStats": visitor_stats,
        "monthStats": month_stats,
        "weekendStats": weekend_stats,
        "pageValues": {
            "comparison": page_values_comp,
            "binned": page_values_binned,
        },
        "exitRates": {
            "comparison": exit_rates_comp,
            "binned": exit_rates_binned,
        },
        "bounceRates": {
            "comparison": bounce_rates_comp,
            "binned": bounce_rates_binned,
        },
        "productDuration": {
            "comparison": product_duration_comp,
            "binned": product_duration_binned,
        },
        "explanations": explanations,
    }

    return eda_payload


def train_and_evaluate_all():
    """
    Main training execution function.
    Trains all 5 algorithms, measures performance, generates feature importances and serializes models.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    ensure_dataset()

    print("[*] Loading raw dataset...")
    df = pd.read_csv(DATASET_PATH)

    # Standardize target
    if df["Revenue"].dtype == object:
        df["Revenue"] = df["Revenue"].astype(str).str.lower().isin(["true", "1", "yes"])
    else:
        df["Revenue"] = df["Revenue"].astype(bool)

    # Standardize Weekend
    if df["Weekend"].dtype == object:
        df["Weekend"] = df["Weekend"].astype(str).str.lower().isin(["true", "1", "yes"])
    else:
        df["Weekend"] = df["Weekend"].astype(bool)

    print(f"[*] Total dataset shape: {df.shape}")

    # Generate EDA stats and save
    print("[*] Generating EDA summary stats...")
    eda_stats = calculate_eda_and_stats(df)
    with open(os.path.join(MODELS_DIR, "eda_stats.json"), "w") as f:
        json.dump(eda_stats, f, indent=2)

    X = df.drop(columns=["Revenue"])
    y = df["Revenue"].astype(int)

    # Stratified Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models_config = {
        "logistic_regression": {
            "name": "Logistic Regression",
            "classifier": LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            ),
        },
        "knn": {
            "name": "k-Nearest Neighbors",
            "classifier": KNeighborsClassifier(
                n_neighbors=15,
            ),
        },
        "decision_tree": {
            "name": "Decision Tree",
            "classifier": DecisionTreeClassifier(
                max_depth=8,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=42,
            ),
        },
        "random_forest": {
            "name": "Random Forest",
            "classifier": RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        },
        "svm": {
            "name": "Support Vector Machine",
            "classifier": SVC(
                C=1.0,
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=42,
            ),
        },
    }

    metrics_results = {}
    fitted_pipelines = {}

    for model_key, cfg in models_config.items():
        print(f"[*] Training {cfg['name']} pipeline...")
        pipeline = Pipeline([
            ("feature_engineer", FeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", cfg["classifier"]),
        ])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        auc = float(roc_auc_score(y_test, y_proba))
        cm = confusion_matrix(y_test, y_pred).tolist()

        metrics_results[model_key] = {
            "key": model_key,
            "name": cfg["name"],
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(auc, 4),
            "confusion_matrix": cm,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        }

        fitted_pipelines[model_key] = pipeline

        # Save individual model pipeline
        model_path = os.path.join(MODELS_DIR, f"{model_key}.joblib")
        joblib.dump(pipeline, model_path)
        print(f"    [OK] {cfg['name']} -> Accuracy: {acc*100:.2f}%, F1: {f1*100:.2f}%, ROC-AUC: {auc:.4f}")

    # Determine Best Model based on ROC-AUC & F1 score
    best_model_key = max(metrics_results.keys(), key=lambda k: (metrics_results[k]["roc_auc"], metrics_results[k]["f1"]))
    print(f"\n[*] Best Overall Model: {metrics_results[best_model_key]['name']} (ROC-AUC: {metrics_results[best_model_key]['roc_auc']}, F1: {metrics_results[best_model_key]['f1']})")

    # Feature Importance extraction from Random Forest
    print("[*] Extracting Feature Importance from Random Forest...")
    rf_pipeline = fitted_pipelines["random_forest"]
    preprocessor = rf_pipeline.named_steps["preprocessor"]
    rf_clf = rf_pipeline.named_steps["classifier"]

    # Extract transformed feature names
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    all_feature_names = ALL_NUMERICAL_FEATURES + cat_feature_names

    importances = rf_clf.feature_importances_
    feature_importance_list = [
        {"feature": name, "importance": round(float(imp), 5)}
        for name, imp in zip(all_feature_names, importances)
    ]
    feature_importance_list.sort(key=lambda x: x["importance"], reverse=True)

    # Also compute aggregated importance by base/engineered concept
    base_group_map = {}
    for item in feature_importance_list:
        feat = item["feature"]
        # Match base group
        if "_" in feat and any(feat.startswith(c + "_") for c in CATEGORICAL_FEATURES):
            base_name = feat.split("_")[0]
        else:
            base_name = feat
        base_group_map[base_name] = base_group_map.get(base_name, 0.0) + item["importance"]

    grouped_importance_list = [
        {"feature": k, "importance": round(v, 5)}
        for k, v in base_group_map.items()
    ]
    grouped_importance_list.sort(key=lambda x: x["importance"], reverse=True)

    feature_importance_payload = {
        "top_features": feature_importance_list[:20],
        "all_features": feature_importance_list,
        "grouped_features": grouped_importance_list[:15],
        "explanation": "Feature importance indicates how strongly each feature contributed to the Random Forest's overall decision-making. It does not imply causation.",
    }

    with open(os.path.join(MODELS_DIR, "feature_importance.json"), "w") as f:
        json.dump(feature_importance_payload, f, indent=2)

    # Save final model metrics payload
    final_metrics_payload = {
        "best_model": best_model_key,
        "best_model_name": metrics_results[best_model_key]["name"],
        "best_roc_auc": metrics_results[best_model_key]["roc_auc"],
        "models": metrics_results,
        "class_imbalance_note": "The dataset contains ~84.5% non-purchase sessions and ~15.5% purchase sessions. We utilized class-weight balancing and evaluated models comprehensively using ROC-AUC, Recall, and F1-Score rather than relying solely on raw Accuracy.",
    }

    with open(os.path.join(MODELS_DIR, "model_metrics.json"), "w") as f:
        json.dump(final_metrics_payload, f, indent=2)

    print("[OK] All 5 models trained, evaluated, and saved successfully in:", MODELS_DIR)


if __name__ == "__main__":
    train_and_evaluate_all()
