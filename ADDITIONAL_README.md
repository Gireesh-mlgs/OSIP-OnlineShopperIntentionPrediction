# OSPI: Comprehensive Technical & Academic Master Reference Manual
## Online Shopper Purchase Intention Intelligence

> **Document Type:** Advanced Technical Specification, ML Theory, & Academic Viva Guide  
> **Target Audience:** College Evaluators, Project Reviewers, ML Engineers & Viva Examiners  
> **Dataset:** UCI Machine Learning Repository — Online Shoppers Purchasing Intention (12,330 Sessions)  
> **Tech Stack:** Python 3.14, FastAPI, Scikit-Learn, Joblib, React 19, Vite, Tailwind CSS, Recharts  

---

## 📑 Table of Contents
1. [Executive Summary & Problem Statement](#1-executive-summary--problem-statement)
2. [Dataset Architecture & Feature Dictionary](#2-dataset-architecture--feature-dictionary)
3. [Domain Feature Engineering & Mathematical Formulations](#3-domain-feature-engineering--mathematical-formulations)
4. [Machine Learning Pipeline & Data Leakage Prevention](#4-machine-learning-pipeline--data-leakage-prevention)
5. [Class Imbalance Mitigation Strategy](#5-class-imbalance-mitigation-strategy)
6. [Comparative Model Analysis (5 Algorithms)](#6-comparative-model-analysis-5-algorithms)
7. [Comprehensive Evaluation Benchmark & Confusion Matrices](#7-comprehensive-evaluation-benchmark--confusion-matrices)
8. [Feature Importance & Behavioral Interpretability](#8-feature-importance--behavioral-interpretability)
9. [Exploratory Data Analysis (EDA) Insights & Business Impact](#9-exploratory-data-analysis-eda-insights--business-impact)
10. [System Architecture & Full-Stack Implementation](#10-system-architecture--full-stack-implementation)
11. [REST API Endpoint Specifications](#11-rest-api-endpoint-specifications)
12. [Comprehensive Viva Voce Q&A Preparation](#12-comprehensive-viva-voce-qa-preparation)

---

## 1. Executive Summary & Problem Statement

### 1.1 The Business & Predictive Dilemma
Modern e-commerce platforms receive high traffic volumes; however, worldwide industry benchmarks establish that the global conversion rate typically averages between **1.5% and 3.5%**, and on this UCI benchmark dataset stands at **15.47%**. 

Traditional web analytics tools (e.g., standard Google Analytics reports) are **purely retrospective**: they illustrate what customers did yesterday or last month. By the time a session has concluded without a transaction, the revenue opportunity has been lost permanently.

### 1.2 The Project Objective
**OSPI (Online Shopper Purchase Intention Intelligence)** transforms web traffic analytics from reactive reporting into **proactive real-time machine learning inference**. During an active browsing session, OSPI:
- Extracts live browsing activity (catalog dwell times, bounce likelihood, exit velocity, page values).
- Calculates non-linear domain features representing user purchase intent.
- Executes classification across 5 machine learning pipelines.
- Outputs continuous purchase probability ($P(\text{Revenue}=1)$), categorized into risk/readiness levels (Very Low, Low, Medium, High, Very High) to trigger targeted interventions (e.g., real-time exit-intent vouchers, proactive chat assistant, expedited one-click checkout).

---

## 2. Dataset Architecture & Feature Dictionary

The platform is trained on the benchmark **UCI Online Shoppers Purchasing Intention Dataset** consisting of **12,330 distinct user sessions** collected over a one-year window to eliminate seasonal selection bias.

### 2.1 Distribution of the Target Variable (`Revenue`)
- **Negative Class (`Revenue = False / 0`):** 10,422 sessions (**84.53%**)
- **Positive Class (`Revenue = True / 1`):** 1,908 sessions (**15.47%**)
- **Imbalance Ratio:** ~ **5.46 : 1** (For every 1 buyer, there are approximately 5.5 non-buyers).

### 2.2 Feature Categorization Table

| Feature Name | Type | Description | Domain Interpretation |
| :--- | :---: | :--- | :--- |
| `Administrative` | Numerical (Discrete) | Number of account/management pages visited | Profile creation, order history review, delivery address edits |
| `Administrative_Duration` | Numerical (Continuous) | Total seconds spent on administrative pages | Friction or thoroughness in account administration |
| `Informational` | Numerical (Discrete) | Number of informational pages visited | About Us, Contact, FAQ, Terms, Privacy Policy |
| `Informational_Duration` | Numerical (Continuous) | Total seconds spent on informational pages | Researching store legitimacy, shipping guidelines |
| `ProductRelated` | Numerical (Discrete) | Number of item/catalog pages browsed | Depth of product browsing and shopping catalog traversal |
| `ProductRelated_Duration` | Numerical (Continuous) | Total seconds browsing catalog items | Dwell time, consideration, product engagement |
| `BounceRates` | Numerical (Continuous) | % of visitors entering page and leaving without triggers | Site disinterest, landing page mismatch, accidental clicks |
| `ExitRates` | Numerical (Continuous) | % of pageviews that were the final ones in a session | Exit velocity; high exit rate indicates imminent abandonment |
| `PageValues` | Numerical (Continuous) | Average monetary value of pages visited prior to purchase | **Single most critical predictive signal** from Google Analytics |
| `SpecialDay` | Numerical (Continuous) | Closeness of browsing date to e-commerce holiday (0.0 to 1.0) | Mother's Day, Valentine's Day proximity (closeness to cutoff dates) |
| `Month` | Categorical (Nominal) | Month of the browsing session (Feb, Mar, May, June, Jul, Aug, Sep, Oct, Nov, Dec) | Seasonal shopping peaks (Cyber Week / Black Friday in Nov) |
| `OperatingSystems` | Categorical (Integer Encoded) | Identifier of client OS (1 to 8: Windows, MacOS, Android, iOS, Linux, etc.) | Hardware ecosystem and device capability proxy |
| `Browser` | Categorical (Integer Encoded) | Identifier of client browser (1 to 13: Chrome, Safari, Firefox, Edge, etc.) | Rendering performance and platform capability |
| `Region` | Categorical (Integer Encoded) | Geographic region ID of visitor (1 to 9) | Regional purchasing power and local shipping zone |
| `TrafficType` | Categorical (Integer Encoded) | Marketing traffic source (1 to 20: Direct, SEO, Paid Ads, Affiliates, Social) | Customer acquisition intent (Direct vs. Paid vs. Banner) |
| `VisitorType` | Categorical (Nominal) | `Returning_Visitor`, `New_Visitor`, or `Other` | Customer loyalty, brand familiarity, prior trust |
| `Weekend` | Boolean | Whether session took place on Saturday or Sunday | Leisure vs. weekday work-hour browsing habits |
| **`Revenue`** (Target) | Boolean | **Whether the session concluded with a purchase** | **Target label (0 = No Purchase, 1 = Purchase)** |

---

## 3. Domain Feature Engineering & Mathematical Formulations

Raw web analytics numbers alone do not capture customer behavioral velocity. OSPI introduces **6 engineered domain features** computed prior to model input:

```
                      ┌───────────────────────────────────────┐
                      │    Raw Session Navigation Signals     │
                      └──────────────────┬────────────────────┘
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
     ┌───────────────────────┐                       ┌───────────────────────┐
     │ Page Volume Metrics   │                       │ Dwell Time Metrics    │
     │ Admin, Info, Product  │                       │ Admin, Info, Product  │
     └───────────┬───────────┘                       └───────────┬───────────┘
                 │                                               │
                 └───────────────────────┬───────────────────────┘
                                         │
        ┌────────────────────────────────┴────────────────────────────────┐
        ▼                                                                 ▼
┌─────────────────────────────────┐                     ┌──────────────────────────────────┐
│  Composite Aggregates:          │                     │  Behavioral Ratios & Rates:      │
│  - TotalPages                   │                     │  - AvgTimePerPage                │
│  - TotalDuration                │                     │  - ProductPageShare              │
│                                 │                     │  - ProductDurationShare          │
│                                 │                     │  - ExitBounceGap                 │
└─────────────────────────────────┘                     └──────────────────────────────────┘
```

### 3.1 Composite Formulations

#### 1. `TotalPages` (Aggregate Navigation Breadth)
$$\text{TotalPages} = \text{Administrative} + \text{Informational} + \text{ProductRelated}$$
* **Domain Justification:** A single total measure of visitor site traversal. Casual switchers click few pages, whereas committed shoppers traverse many.

#### 2. `TotalDuration` (Total Session Investment in Seconds)
$$\text{TotalDuration} = \text{Administrative\_Duration} + \text{Informational\_Duration} + \text{ProductRelated\_Duration}$$
* **Domain Justification:** Quantifies total customer attention and time investment.

#### 3. `AvgTimePerPage` (Engagement Velocity)
$$\text{AvgTimePerPage} = \begin{cases} \frac{\text{TotalDuration}}{\text{TotalPages}}, & \text{if } \text{TotalPages} > 0 \\ 0, & \text{otherwise} \end{cases}$$
* **Domain Justification:** Distinguishes between rapid skimming (low duration per page) versus thoughtful consideration (high duration per page).

#### 4. `ProductPageShare` (Catalog Concentration Ratio)
$$\text{ProductPageShare} = \begin{cases} \frac{\text{ProductRelated}}{\text{TotalPages}} \times 100, & \text{if } \text{TotalPages} > 0 \\ 0, & \text{otherwise} \end{cases}$$
* **Domain Justification:** A visitor spending 95% of their page views in product catalogs has commercial intent, while one spending 80% on administrative pages may be resolving account disputes.

#### 5. `ProductDurationShare` (Catalog Dwell Concentration Ratio)
$$\text{ProductDurationShare} = \begin{cases} \frac{\text{ProductRelated\_Duration}}{\text{TotalDuration}} \times 100, & \text{if } \text{TotalDuration} > 0 \\ 0, & \text{otherwise} \end{cases}$$
* **Domain Justification:** Represents what percentage of customer attention was devoted specifically to revenue-generating items.

#### 6. `ExitBounceGap` (Abandonment Hazard Differential)
$$\text{ExitBounceGap} = \text{ExitRates} - \text{BounceRates}$$
* **Domain Justification:** A bounce occurs when a visitor lands and leaves immediately (1 pageview). An exit occurs on the final page of a multi-page session. A high positive gap indicates that the user stayed for multiple pages before leaving, providing a cleaner signal of session fatigue.

---

## 4. Machine Learning Pipeline & Data Leakage Prevention

### 4.1 What is Data Leakage and How is it Prevented?
In academic and enterprise ML, a common flaw is **preprocessing data before train/test splitting** (e.g., computing the global mean for imputation or global variance for scaling across all records). This leaks information from the test set into training, inflating metrics unrealistically.

**OSPI strictly isolates training and testing:**
1. A stratified 80/20 split is performed first:
   - Training Set: **9,864 sessions** (Maintains 15.47% positive ratio)
   - Test Set: **2,466 sessions** (Maintains 15.47% positive ratio)
2. All transformations (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) are encapsulated inside a Scikit-Learn `Pipeline` and `ColumnTransformer`.
3. The preprocessors are fitted **strictly on the training split** (`fit_transform`) and only applied (`transform`) to the test hold-out split and live inference requests.

### 4.2 Preprocessing Architecture

```
Incoming Raw Session Data (17 Features)
                  │
                  ▼
   [ FeatureEngineer Transformer ]
   (Appends 6 Engineered Signals -> 23 Total Features)
                  │
                  ▼
         [ ColumnTransformer ]
                  │
       ┌──────────┴──────────┐
       ▼                     ▼
[ Numerical Branch ]  [ Categorical Branch ]
- 16 Features         - 7 Features
- SimpleImputer       - SimpleImputer
  (strategy='median')   (strategy='most_frequent')
- StandardScaler()    - OneHotEncoder
  (z = (x - μ) / σ)     (handle_unknown='ignore')
       └──────────┬──────────┘
                  ▼
        [ Transformed Dense/Sparse Vector ]
                  │
                  ▼
       [ Classification Estimator ]
       (RF / SVM / LogReg / DT / k-NN)
```

---

## 5. Class Imbalance Mitigation Strategy

### 5.1 The Accuracy Paradox in Imbalanced Classification
If a naive classifier simply predicts `0` (No Purchase) for 100% of sessions:
$$\text{Accuracy} = \frac{10,422 + 0}{12,330} = 84.53\%$$
Such a model would be **100% useless in practice** because it identifies **0 buyers** ($\text{Recall} = 0\%$). Thus, **accuracy is a misleading metric for this problem**.

### 5.2 Penalized Cost-Sensitive Learning (`class_weight='balanced'`)
To resolve this, models that support cost-sensitive learning (`RandomForest`, `LogisticRegression`, `DecisionTree`, `SVC`) are trained using **heuristic class reweighting**:

$$W_j = \frac{N_{\text{samples}}}{N_{\text{classes}} \times N_j}$$

Where:
- $W_0$ (Weight for non-purchase): $\frac{9864}{2 \times 8338} \approx 0.59$
- $W_1$ (Weight for purchase): $\frac{9864}{2 \times 1526} \approx 3.23$

**Effect:** Misclassifying a genuine buyer carries **~5.5× higher penalty loss** during backpropagation/optimization than misclassifying a non-buyer. This shifts the decision boundary to prioritize **Sensitivity (Recall)** and maximize **ROC-AUC**.

---

## 6. Comparative Model Analysis (5 Algorithms)

| Model Name | Core Mathematical Principle | Strengths | Limitations |
| :--- | :--- | :--- | :--- |
| **Random Forest Classifier** | Ensemble Bagging of 300 decorrelated decision trees using bootstrap aggregation and random feature subspacing. | Handles non-linear feature interactions, resistant to overfitting, robust to outliers, outputs Gini feature importance. | Larger memory footprint (~16MB serialized pipeline), slower inference than simple linear models. |
| **Support Vector Classifier (SVC)** | Finds optimal maximum-margin hyperplane separating classes in high-dimensional Hilbert space using Radial Basis Function (RBF) Kernel: $K(x, x') = \exp(-\gamma \|x - x'\|^2)$. | Exceptional generalization in non-linear transformed space, high precision on borderline decision boundaries. | $O(N^3)$ computational training complexity; requires Platt scaling (`probability=True`) for calibrated probabilities. |
| **Logistic Regression** | Linear model fitting log-odds via Sigmoid link function: $P(Y=1\|X) = \frac{1}{1 + e^{-(\beta_0 + \beta^T X)}}$ with $L_2$ Ridge regularization. | Ultra-fast inference (<1ms), highly interpretable coefficient weights, transparent probabilistic baseline. | Cannot capture non-linear interactions without manual polynomial expansion; bounded linear decision boundary. |
| **Decision Tree (CART)** | Recursive binary partitioning minimizing Gini Impurity: $I_G(p) = 1 - \sum_{i=1}^J p_i^2$. Constrained with `max_depth=8`, `min_samples_leaf=10`. | Human-readable logic tree, natural handling of numerical and categorical splits without monotonic assumptions. | High variance, prone to greedy sub-optimal splits without bagging; stepped decision surfaces. |
| **k-Nearest Neighbors (k-NN)** | Non-parametric instance-based lazy learner classifying query vector based on majority vote of $k=15$ neighbors using Euclidean distance: $d(p, q) = \sqrt{\sum (p_i - q_i)^2}$. | Makes zero parametric assumptions about underlying distribution; intuitively clusters similar shopper journeys. | Sensitive to the curse of dimensionality; does not support class weights natively, leading to low minority recall (30.6%). |

---

## 7. Comprehensive Evaluation Benchmark & Confusion Matrices

### 7.1 Stratified Hold-Out Test Benchmark (2,466 Test Samples)

| Algorithm | Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC | Status / Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 🌟 **Random Forest Classifier** | **86.33%** | **54.00%** | **79.58%** | **0.6434** | **0.9179** | 🥇 **Best Overall Champion** |
| **Support Vector Machine (SVC)** | 86.05% | 53.45% | 76.96% | 0.6309 | 0.9023 | 🥈 High Precision & Generalization |
| **Logistic Regression** | 84.55% | 50.09% | 76.18% | 0.6044 | 0.8965 | 🥉 Reliable Linear Baseline |
| **Decision Tree Classifier** | 82.81% | 46.89% | **82.98%** | 0.5992 | 0.8882 | Highest Minority Sensitivity |
| **k-Nearest Neighbors (k=15)** | 87.55% | **73.58%** | 30.63% | 0.4325 | 0.8342 | Severe Minority Under-detection |

### 7.2 Confusion Matrix Breakdown ($2 \times 2$)

In binary classification for e-commerce:
- **True Negative (TN):** Predicted No Purchase $\to$ Actual No Purchase (Correctly ignored passive visitors)
- **False Positive (FP):** Predicted Purchase $\to$ Actual No Purchase (Wasted promotional discount/nudge)
- **False Negative (FN):** Predicted No Purchase $\to$ Actual Purchase (**Costliest mistake:** Missed high-intent customer who may abandon)
- **True Positive (TP):** Predicted Purchase $\to$ Actual Purchase (Correctly intercepted customer converted)

```
                       Actual: No Purchase (0)    Actual: Purchase (1)
Predicted: No (0)       [ True Negative (TN)  ]    [ False Negative (FN) ]
Predicted: Yes (1)      [ False Positive (FP) ]    [ True Positive (TP)  ]
```

#### Detailed Confusion Matrices on 2,466 Test Records:

```text
1. Random Forest (Balanced, ROC-AUC: 0.9179):
   TN: 1,825  |  FP: 259
   FN:    78  |  TP: 304   -> Captures 304 out of 382 buyers (79.58% Recall)

2. Support Vector Machine (RBF, ROC-AUC: 0.9023):
   TN: 1,828  |  FP: 256
   FN:    88  |  TP: 294   -> Captures 294 out of 382 buyers (76.96% Recall)

3. Logistic Regression (L2, ROC-AUC: 0.8965):
   TN: 1,794  |  FP: 290
   FN:    91  |  TP: 291   -> Captures 291 out of 382 buyers (76.18% Recall)

4. Decision Tree (CART, ROC-AUC: 0.8882):
   TN: 1,725  |  FP: 359
   FN:    65  |  TP: 317   -> Captures 317 out of 382 buyers (82.98% Recall, highest sensitivity)

5. k-Nearest Neighbors (k=15, ROC-AUC: 0.8342):
   TN: 2,042  |  FP:  42
   FN:   265  |  TP: 117   -> Misses 265 buyers! (Only 30.63% Recall due to class bias)
```

---

## 8. Feature Importance & Behavioral Interpretability

Random Forest computes **Mean Decrease in Impurity (MDI / Gini Importance)** by measuring the total reduction in node Gini impurity brought by each feature across all 300 trees.

### 8.1 Top 10 Feature Importance Weights

```
Rank  Feature Name                  Gini Weight   Relative Influence
──────────────────────────────────────────────────────────────────────────
#1    PageValues                    0.4188 (41.9%) ████████████████████
#2    ExitRates                     0.0695  (7.0%) ███
#3    ProductRelated_Duration       0.0466  (4.7%) ██
#4    TotalDuration (Engineered)    0.0445  (4.4%) ██
#5    BounceRates                   0.0388  (3.9%) █
#6    TotalPages (Engineered)       0.0359  (3.6%) █
#7    ProductRelated                0.0344  (3.4%) █
#8    ExitBounceGap (Engineered)    0.0325  (3.3%) █
#9    AvgTimePerPage (Engineered)   0.0307  (3.1%) █
#10   ProductPageShare (Engineered) 0.0293  (2.9%) █
```

### 8.2 Interpretability Takeaways:
1. **The Overwhelming Dominance of `PageValues` (41.9%):**
   - Google Analytics calculates `PageValue` by dividing total ecommerce revenue generated by the number of unique pageviews for that page prior to purchase.
   - If a session visits pages with a historical track record of closing sales (e.g., cart confirmation, checkout steps, high-intent product tiers), the probability of purchasing surges exponentially.
2. **The Exit vs. Bounce Dynamics (10.9% combined):**
   - High bounce rates correlate almost exclusively with non-buyers.
   - Low exit rates combined with high product dwell time signal active browsing.
3. **Engineered Features Contribution:**
   - Engineered features account for **~20.5%** of the collective decision weight, proving that creating composite interaction terms markedly enriches tree partition quality.

---

## 9. Exploratory Data Analysis (EDA) Insights & Business Impact

### 9.1 The "New Visitor" Conversion Paradox
- **Returning Visitors:** 10,551 sessions | 1,470 purchases | **13.93% conversion rate**
- **New Visitors:** 1,694 sessions | 422 purchases | **24.91% conversion rate**
* **Key Finding:** Even though returning visitors represent the vast majority of traffic (~85.5%), **first-time visitors convert at nearly DOUBLE the rate (24.91% vs 13.93%)**.
* **Actionable Business Strategy:** First-time visitors frequently arrive via intentional search queries or high-intent affiliate links with specific purchasing objectives. Frictionless onboarding and instant guest checkout capture this cohort before drop-off.

### 9.2 Month-by-Month Seasonality Dynamics
- **November (Cyber Month):** 2,998 sessions | 760 purchases | **25.35% conversion rate** (Highest absolute volume and buyer density).
- **May (Spring):** 3,364 sessions | 365 purchases | **10.85% conversion rate** (High window shopping, low conversion).
- **February:** 184 sessions | 3 purchases | **1.63% conversion rate** (Post-holiday spending slump).
* **Key Finding:** Consumer intent is heavily coupled with calendar seasonality and holiday sales events.

### 9.3 The Weekend vs. Weekday Effect
- **Weekend Sessions:** 2,868 sessions | 499 purchases | **17.40% conversion rate**
- **Weekday Sessions:** 9,462 sessions | 1,409 purchases | **14.89% conversion rate**
* **Key Finding:** Shoppers browsing on weekends demonstrate a +2.51% higher conversion probability, likely attributable to increased leisure time, fewer work distractions, and relaxed purchase deliberation.

---

## 10. System Architecture & Full-Stack Implementation

```
┌────────────────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER (BROWSER)                          │
│                                                                        │
│   React 19 + Vite SPA                                                  │
│   ├── Lucide Icons + Tailwind Glassmorphism                            │
│   ├── Framer Motion Dynamic Transitions                                │
│   ├── Interactive Gauge & Real-time Sliders                            │
│   └── Recharts (Donut, Grouped Bar, Confusion Heatmaps, Radar)         │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                         HTTP / REST API (Port 5173 -> 8000)
                                    │
┌───────────────────────────────────▼────────────────────────────────────┐
│                       SERVER LAYER (FASTAPI)                           │
│                                                                        │
│   Uvicorn Async ASGI Worker (Python 3.14)                              │
│   ├── CORS Middleware (Cross-Origin Resource Sharing)                  │
│   ├── Pydantic Input Validation Schema (ShopperInput)                  │
│   └── In-Memory State Cache (Models, Precomputed Metrics, UCI Dataset) │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                               Inference / Data
                                    │
┌───────────────────────────────────▼────────────────────────────────────┐
│                    MACHINE LEARNING ENGINE (SCIKIT-LEARN)              │
│                                                                        │
│   Trained Joblib Pipelines:                                            │
│   ├── random_forest.joblib (Champion Model)                            │
│   ├── svm.joblib                                                       │
│   ├── logistic_regression.joblib                                       │
│   ├── decision_tree.joblib                                             │
│   └── knn.joblib                                                       │
│                                                                        │
│   Static Artifacts:                                                    │
│   ├── model_metrics.json (Accuracy, Precision, Recall, F1, ROC-AUC)     │
│   ├── feature_importance.json (Gini MDI scores)                        │
│   └── eda_stats.json (8 empirical distribution datasets)               │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 11. REST API Endpoint Specifications

All endpoints return JSON and are accessible at `http://127.0.0.1:8000`:

| Method | Route | Description | Query / Body Parameters |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | Service health status and loaded pipelines | None |
| `GET` | `/api/stats` | Executive KPI figures (Total, Purchases, Conversion %, Models) | None |
| `GET` | `/api/models` | Comprehensive metrics and confusion matrices for all 5 models | None |
| `GET` | `/api/eda` | Precomputed statistical distributions for the 8 EDA charts | None |
| `GET` | `/api/feature-importance` | Gini importance weights sorted descending | None |
| `GET` | `/api/dataset` | Paginated search across 12,330 records | `page`, `page_size`, `search`, `revenue`, `visitor_type`, `month`, `sort_by`, `sort_order` |
| `POST` | `/api/predict` | Real-time session inference endpoint | JSON body (`ShopperInput` schema) |

---

## 12. Comprehensive Viva Voce Q&A Preparation

### Q1: Why did you choose the Online Shoppers Purchasing Intention dataset?
**Ideal Viva Answer:**  
> "We selected the benchmark UCI dataset because it addresses a fundamental problem in modern e-commerce: live session abandonment. Unlike synthetic or trivial datasets, this dataset exhibits real-world complexities: severe class imbalance (84.5% non-buyers vs 15.5% buyers), mixed feature modalities (numerical duration metrics and categorical attributes), and high-dimensional interactions. This provides a genuine test of machine learning pipeline engineering and cost-sensitive learning."

### Q2: Why is raw Accuracy an inadequate evaluation metric here?
**Ideal Viva Answer:**  
> "With an 84.53% majority of non-purchasing visitors, a trivial dummy model predicting 'No Purchase' for every visitor achieves an 84.53% accuracy while completely failing to identify a single customer who intends to buy. In e-commerce, the business objective is to intercept potential buyers before they leave. Hence, we prioritize **Recall (Sensitivity)**, **F1-Score**, and **ROC-AUC** (Area Under the ROC Curve), which evaluates discrimination ability across all classification thresholds independent of base class distribution."

### Q3: How did you mitigate class imbalance during model training?
**Ideal Viva Answer:**  
> "We implemented cost-sensitive learning by applying `class_weight='balanced'` to Random Forest, SVM, Decision Tree, and Logistic Regression. This automatically computes weights inversely proportional to class frequencies, penalizing errors on the minority purchase class by approximately 5.5 times higher than the majority class. As a result, our Random Forest achieves a 79.58% recall on hold-out test data."

### Q4: Why did Random Forest outperform other algorithms?
**Ideal Viva Answer:**  
> "Random Forest combines 300 decorrelated decision trees using bagging (bootstrap aggregation) and random feature subspacing. Web browsing behavior involves complex non-linear thresholds—such as high PageValues paired with low exit rates. Single decision trees overfit to these interactions, while linear models like Logistic Regression cannot capture them without explicit feature crosses. Random Forest handles non-linearities naturally, resists overfitting through variance reduction, and achieved the highest ROC-AUC of 0.9179."

### Q5: What is the significance of the engineered features?
**Ideal Viva Answer:**  
> "Raw page views and raw durations in isolation fail to measure engagement intensity. We engineered composite ratios such as `AvgTimePerPage` (dwell velocity), `ProductPageShare` (catalog concentration), and `ExitBounceGap` (abandonment hazard). In our Gini feature importance analysis, these engineered features accounted for over 20% of the aggregate predictive weight, directly improving tree split quality."

### Q6: How did you ensure there was no data leakage in the pipeline?
**Ideal Viva Answer:**  
> "We adhered to strict ML engineering principles: the dataset was partitioned into train (80%) and test (20%) subsets using stratified sampling prior to any preprocessing. All imputation (`SimpleImputer`), scaling (`StandardScaler`), and encoding (`OneHotEncoder`) were encapsulated inside a Scikit-Learn `ColumnTransformer` within a unified `Pipeline`. The transformations were fitted strictly on the training set and merely applied to the test split and live prediction requests."

### Q7: Why did k-Nearest Neighbors perform poorly on Recall?
**Ideal Viva Answer:**  
> "k-NN is an instance-based distance classifier that does not natively support class weighting. In a high-dimensional feature space (after one-hot encoding), minority class instances are heavily outnumbered in Euclidean neighborhoods. Consequently, when $k=15$, the majority class overwhelmingly dominates the neighbor vote, dropping buyer recall down to 30.63%."

### Q8: What does `PageValues` represent and why is its importance so high?
**Ideal Viva Answer:**  
> "`PageValues` is a metric derived from Google Analytics that represents the average value of a web page visited by a user prior to completing a purchase transaction. A high PageValue indicates the visitor navigated to high-intent pages such as product checkout, cart reviews, or high-converting product categories. It represents direct historical purchase proximity, making it the strongest single predictor (41.9% Gini importance) in the model."

---

*Authored for the Online Shopper Purchase Intention Intelligence (OSPI) Project Demonstration & Viva Voce Examination.*
