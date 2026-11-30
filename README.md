# OSPI — Online Shopper Purchase Intention Intelligence
## Local Terminal Machine Learning Engine (Phase 1)

> **A terminal-operable machine learning classification system for inferring e-commerce shopper purchase intent in real time.**  
> Built with **Python 3.11+**, **Scikit-Learn**, **Pandas**, **NumPy**, **Joblib**, and **Matplotlib**.

---

## 📌 1. Project Overview & Objectives

**OSPI (Online Shopper Purchase Intention Intelligence)** is a fully local, terminal-operable machine learning engine that analyzes live e-commerce browsing telemetry to predict whether a visitor will complete a purchase (`Revenue = 1`) or abandon their session without converting (`Revenue = 0`).

### Problem Statement
Standard analytics packages (e.g., standard Google Analytics reports) are **retrospective**—they inform business managers what happened after sessions have already concluded. By the time an unassisted user closes their tab, the opportunity to convert them is lost.

### Objective
Provide a lightweight, local, zero-cloud machine learning engine that:
1. Consumes behavioral signals during active shopping sessions.
2. Computes domain-specific behavioral velocity metrics without data leakage.
3. Evaluates predictions across 5 machine learning pipelines.
4. Outputs real-time purchase probability and human-readable intent classifications.
5. Operates 100% offline via clean command-line commands and an interactive terminal CLI.
6. Serves as the foundation for **Phase 2: Browser Extension Integration**.

---

## 🏗️ 2. Project Architecture & Directory Structure

```text
online-shopper-prediction/
├── data/
│   ├── README.md                      # Dataset specifications & acquisition guide
│   ├── online_shoppers.csv            # Benchmark dataset (12,330 sessions)
│   └── sample_sessions.csv            # Ready-to-use sample sessions for testing
├── models/
│   ├── best_model.joblib              # Champion pipeline (Random Forest)
│   ├── random_forest.joblib           # Trained Random Forest pipeline
│   ├── svm.joblib                     # Trained Support Vector Machine pipeline
│   ├── logistic_regression.joblib    # Trained Logistic Regression pipeline
│   ├── decision_tree.joblib          # Trained Decision Tree pipeline
│   └── knn.joblib                    # Trained k-Nearest Neighbors pipeline
├── reports/
│   ├── model_metrics.json             # Evaluated metrics, confusion matrices, latencies
│   ├── feature_importance.json        # Gini MDI importance rankings
│   ├── predictions.csv                # Output of batch CSV inference
│   ├── confusion_matrix.png           # Confusion matrix heatmap (offline plot)
│   └── roc_curves.png                 # Multi-model ROC comparison curve
├── src/
│   ├── __init__.py                    # Package initialization
│   ├── config.py                      # Paths, schemas, hyperparameters, presets
│   ├── data_loader.py                 # Schema validation & stratified splitting
│   ├── feature_engineering.py         # 6 domain-engineered features & Transformer
│   ├── preprocessing.py               # ColumnTransformer (Scaling & One-Hot Encoding)
│   ├── train.py                       # Local training & model serialization
│   ├── evaluate.py                    # Saved model evaluator & confusion matrix printer
│   ├── predict.py                     # Single-session and batch CSV prediction engine
│   ├── dataset_analysis.py            # Empirical dataset statistics & EDA
│   └── cli.py                         # Interactive 8-option terminal menu
├── tests/
│   ├── test_data_loader.py            # Schema validation & split consistency tests
│   ├── test_feature_engineering.py    # Arithmetic & zero-division safety tests
│   ├── test_preprocessing.py          # ColumnTransformer & unknown category tests
│   └── test_prediction.py             # Inference validation & batch CSV tests
├── legacy_web/                        # Archived Phase 0 full-stack web artifacts
│   ├── backend/                       # Archived FastAPI service
│   └── frontend/                      # Archived React / Vite SPA
├── requirements.txt                   # Minimal local Python dependencies
├── run.bat                            # Windows double-click CLI launcher
├── run.ps1                            # PowerShell launcher script
├── .gitignore
├── ADDITIONAL_README.md               # Advanced Academic Viva Reference Manual
└── README.md                          # Master project documentation
```

---

## ⚙️ 3. Environment Setup & Installation

### Prerequisites
* Windows 10/11, macOS, or Linux.
* Python 3.11, 3.12, 3.13, or 3.14.

### 1. Clone or Open the Workspace
```powershell
cd c:\Users\lenovo\Desktop\Project\online-shopper-prediction
```

### 2. Install Required Dependencies
Run in Windows PowerShell:
```powershell
py -3 -m pip install -r requirements.txt
```
*(Dependencies: `pandas`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`, `pytest`)*

### 3. Verify Dataset Placement
The dataset is pre-installed at `data/online_shoppers.csv`. If missing:
```powershell
# Automatic download via data_loader:
py -3 -c "from src.data_loader import load_dataset; load_dataset()"
```

---

## 🚀 4. How to Run the Application

### Option A: Interactive Terminal Menu (Recommended)
Launch the interactive terminal interface:
```powershell
py -3 -m src.cli
```
Or simply double-click **`run.bat`** (or run `.\run.ps1` in PowerShell).

```text
========================================
 OSPI - LOCAL PURCHASE INTELLIGENCE     
========================================

1. Train all models
2. Evaluate and compare models
3. Predict from manual session input
4. Predict from a CSV file
5. Analyze the dataset
6. View feature importance
7. Check model status
8. Exit

Select an option:
```

---

### Option B: Direct Command-Line Commands

All modules support standalone command-line usage and `--help`:

#### 1. Train All Models
Trains all 5 models, performs hold-out testing, and serializes `.joblib` pipelines:
```powershell
py -3 -m src.train
```
*Optional Flags:*
* `--model random_forest`: Train only a specific model (`random_forest`, `svm`, `logistic_regression`, `decision_tree`, `knn`).
* `--seed 42`: Set custom random seed for reproducibility.
* `--data path/to/dataset.csv`: Specify an alternate dataset file.

#### 2. Evaluate Saved Models
Loads models from `models/` and computes comparison benchmarks:
```powershell
py -3 -m src.evaluate
```
*Generates offline plots in `reports/confusion_matrix.png` and `reports/roc_curves.png`.*

#### 3. Predict from Predefined Presets
Test session scenarios without manual typing:
```powershell
# High-Intent Shopper (November Black Friday session):
py -3 -m src.predict --preset high_intent_shopper

# Casual Window Shopper (May Spring session):
py -3 -m src.predict --preset casual_window_shopper

# Immediate Bounce Session (1 page, zero dwell time):
py -3 -m src.predict --preset immediate_bounce
```

#### 4. Predict from Manual Terminal Input
Interactively enter session metrics:
```powershell
py -3 -m src.predict
```

#### 5. Predict Batch Sessions from CSV
Takes any CSV with the 17 raw features (target `Revenue` is **not** required) and exports predictions:
```powershell
py -3 -m src.predict --input data/sample_sessions.csv --output reports/predictions.csv
```

#### 6. Run Empirical Dataset Analysis (EDA)
Displays conversion breakdowns by visitor type, month seasonality, weekend behavior, and PageValues:
```powershell
py -3 -m src.dataset_analysis
```

#### 7. Run Automated Pytest Suite
Verifies all 18 unit tests:
```powershell
py -3 -m pytest tests/ -v
```

---

## 📊 5. Dataset Specifications & Class Imbalance

* **Origin:** [UCI Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
* **Total Records:** 12,330 browsing sessions.
* **Class Imbalance:**
  * **No Purchase (`0`):** 10,422 sessions (**84.53%**)
  * **Purchase (`1`):** 1,908 sessions (**15.47%**)
  * **Imbalance Ratio:** ~5.46 : 1.

### The Accuracy Paradox & Imbalance Strategy
A naive model that always predicts `0` (No Purchase) would achieve **84.53% accuracy** while capturing **0 buyers** ($\text{Recall} = 0\%$).

To ensure real-world business utility:
1. Stratified 80/20 train/test splitting preserves class ratios across splits.
2. Cost-sensitive weighting (`class_weight='balanced'`) applies ~5.5× higher penalty loss to positive class misclassifications:
   $$W_j = \frac{N_{\text{samples}}}{N_{\text{classes}} \times N_j}$$
3. Primary model ranking is governed by **ROC-AUC** and **Recall**, not raw accuracy.

---

## ⚙️ 6. Domain Feature Engineering

Calculated identically during training and inference in `src/feature_engineering.py`:

| Feature | Formula | Domain Meaning |
| :--- | :--- | :--- |
| **`TotalPages`** | $\text{Admin} + \text{Info} + \text{ProductRelated}$ | Total navigation breadth across the site. |
| **`TotalDuration`** | $\text{Admin\_Dur} + \text{Info\_Dur} + \text{Product\_Dur}$ | Total customer attention investment in seconds. |
| **`AvgTimePerPage`** | $\frac{\text{TotalDuration}}{\text{TotalPages}}$ *(0 if TotalPages == 0)* | Dwell velocity; differentiates skimming from consideration. |
| **`ProductPageShare`** | $\frac{\text{ProductRelated}}{\text{TotalPages}} \times 100$ *(0 if TotalPages == 0)* | Catalog focus percentage. |
| **`ProductDurationShare`** | $\frac{\text{ProductRelated\_Duration}}{\text{TotalDuration}} \times 100$ *(0 if TotalDuration == 0)* | Percentage of time spent on revenue-generating items. |
| **`ExitBounceGap`** | $\text{ExitRates} - \text{BounceRates}$ | Abandonment hazard spread; identifies multi-page session fatigue. |

---

## 🤖 7. Machine Learning Algorithms & Benchmark Results

### Tested Classifiers
1. **Random Forest Classifier (Champion):** 300 bagged trees, `max_depth=12`, `class_weight='balanced'`. Top discriminative power and non-linear feature interaction capture.
2. **Support Vector Machine (SVC):** RBF kernel in high-dimensional transformed space with probability calibration.
3. **Logistic Regression:** L2 regularized linear baseline with high explainability and ultra-fast inference.
4. **Decision Tree (CART):** Single tree with `max_depth=8` and `min_samples_leaf=10`. Highest buyer sensitivity.
5. **k-Nearest Neighbors (k=15):** Distance-based instance classifier. Suffers from majority class bias due to lack of native class weighting.

### Benchmark Results (Stratified Hold-Out Test Set: 2,466 Sessions)

| Model Algorithm | Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC | Train Time | Inference Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🌟 **Random Forest Classifier** | **86.33%** | **54.00%** | **79.58%** | **0.6434** | **0.9179** | 0.85s | **0.04 ms/sample** |
| **Support Vector Machine (SVC)** | 86.05% | 53.45% | 76.96% | 0.6309 | 0.9023 | 29.95s | 0.36 ms/sample |
| **Logistic Regression** | 84.55% | 50.09% | 76.18% | 0.6044 | 0.8965 | **0.21s** | **0.03 ms/sample** |
| **Decision Tree Classifier** | 82.81% | 46.89% | **82.98%** | 0.5992 | 0.8882 | **0.16s** | **0.03 ms/sample** |
| **k-Nearest Neighbors (k=15)** | 87.55% | **73.58%** | 30.63% | 0.4325 | 0.8342 | **0.12s** | 0.48 ms/sample |

*All metrics are verified from direct execution on hold-out test data.*

---

## 🔍 8. Random Forest Feature Importance

Extracted using Gini Mean Decrease in Impurity (MDI):

```text
Rank   Feature Name                   Gini Weight   Relative Influence
----------------------------------------------------------------------
#1     PageValues                     0.41876       ████████████████████
#2     ExitRates                      0.06953       ███
#3     ProductRelated_Duration        0.04658       ██
#4     TotalDuration (Engineered)     0.04446       ██
#5     BounceRates                    0.03877       █
#6     TotalPages (Engineered)        0.03595       █
#7     ProductRelated                 0.03444       █
#8     ExitBounceGap (Engineered)     0.03254       █
#9     AvgTimePerPage (Engineered)    0.03071       █
#10    ProductPageShare (Engineered)  0.02931       █
```

* **PageValues (41.9%):** Strongest single signal. High PageValues indicate that a user has visited pages historically tied to successful purchases (e.g., checkout and cart review).
* **Engineered Signals (~20.5% combined):** Non-linear behavioral velocity features contribute over one-fifth of the total tree split decisions.

---

## 🛡️ 9. Data Leakage Prevention

To ensure valid academic evaluation:
1. Stratified 80/20 train/test splitting occurs **before** any transformations are computed.
2. Imputation (`SimpleImputer`), scaling (`StandardScaler`), and categorical encoding (`OneHotEncoder`) are encapsulated inside a Scikit-Learn `ColumnTransformer` within a unified `Pipeline`.
3. Preprocessors are fitted **strictly on the training split** and only applied to the test split and live inference sessions.

---

## ⚠️ 10. Known Limitations

1. **`PageValues` Availability in Live Sessions:** In the benchmark dataset, `PageValues` is derived from Google Analytics historical revenue attribution. In a live client-side browser extension, `PageValues` is typically unavailable unless integrated with merchant analytics.
2. **Class Imbalance in k-NN:** k-NN does not support cost-sensitive class weighting natively, leading to low minority recall (30.63%).
3. **Static Session Aggregation:** The benchmark dataset records aggregated session metrics rather than sequential clickstream timestamps.

---

## 🔮 11. Phase 2 Roadmap: Browser Extension Compatibility

The Phase 1 terminal engine is modularized to support future browser extension development without altering core ML logic:

```
[ Phase 2 Browser Extension (Manifest V3) ]
  ├── Content Script (Measures tab dwell time, active scroll, product page views)
  ├── Background Service Worker (Aggregates session velocity)
  └── Lightweight Localhost REST / Native Messaging Interface
                 │
                 ▼
[ OSPI Local ML Engine (src/predict.py) ]
  ├── Extension-Adapted Model (trained without PageValues)
  └── Instant Probability Output -> Triggers Client Shopping Nudge
```

### Key Considerations for Phase 2:
* **Minimal Permissions:** Only access active e-commerce tab URLs. Never collect passwords, payment info, personal form inputs, or unrelated history.
* **Extension-Specific Feature Model:** Train a companion model that excludes `PageValues` to rely solely on client-observable telemetry (dwell time, page view counts, scroll depth, category switches).
* **Local Privacy:** All inference will execute on the user's local machine without transmitting browsing data to remote cloud servers.

---

## 🛠️ 12. Troubleshooting Common Issues

| Issue | Cause | Solution |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'src'` | Running from the wrong directory | Ensure your working directory is the project root `online-shopper-prediction` and run with `py -3 -m src.<module>`. |
| `FileNotFoundError: No trained model pipeline found` | Models have not been trained yet | Run `py -3 -m src.train` or select Option 1 in `py -3 -m src.cli`. |
| `ValueError: Missing required feature(s)` | Custom CSV missing required column | Check `data/README.md` for required columns or compare against `data/sample_sessions.csv`. |
| Matplotlib display warnings | Headless environment | The evaluation module automatically uses the non-interactive `Agg` backend and saves plots directly to `reports/`. |

---

## 📄 13. License & Academic Citation

Developed for academic demonstration and viva voce examination in Machine Learning and Predictive Analytics.

* **Dataset Citation:** Sakar, C.O., Polat, S.O., Katircioglu, M. et al. *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks.* Neural Comput & Applic 31, 6893–6908 (2019).
