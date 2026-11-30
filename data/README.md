# OSPI Dataset Documentation

This directory contains the dataset used for training, evaluating, and testing the **Online Shopper Purchase Intention Intelligence (OSPI)** local machine learning engine.

---

## 1. Dataset Source
* **Origin:** [UCI Machine Learning Repository: Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
* **Collected By:** C. Sakar, S. Polat, M. Katircioglu, Y. Kastro (Bogazici University & Istanbul Technical University)
* **Total Sessions:** 12,330 distinct user sessions over a 1-year recording window.
* **Target Label:** `Revenue` (Boolean: `True` = Transaction completed, `False` = Session abandoned without purchase).

---

## 2. Class Distribution
* **No Purchase (`Revenue = False`):** 10,422 sessions (**84.53%**)
* **Purchase (`Revenue = True`):** 1,908 sessions (**15.47%**)
* **Imbalance Ratio:** ~5.46 : 1.

---

## 3. Schema & Feature Definitions

### Numerical Features (10 Raw Features)
| Column | Type | Description |
| :--- | :---: | :--- |
| `Administrative` | Integer | Number of administrative / account pages visited |
| `Administrative_Duration` | Float | Total seconds spent on administrative pages |
| `Informational` | Integer | Number of informational (FAQ, policy, about) pages visited |
| `Informational_Duration` | Float | Total seconds spent on informational pages |
| `ProductRelated` | Integer | Number of catalog and product pages viewed |
| `ProductRelated_Duration` | Float | Total seconds spent browsing catalog products |
| `BounceRates` | Float | Percentage of visitors who enter and leave without further requests |
| `ExitRates` | Float | Percentage of pageviews that were the final ones in a session |
| `PageValues` | Float | Average monetary value of pages visited prior to checkout |
| `SpecialDay` | Float | Proximity to a holiday or shopping day (0.0 to 1.0) |

### Categorical Features (7 Features)
| Column | Type | Valid Values / Examples | Description |
| :--- | :---: | :---: | :--- |
| `Month` | String | `Jan`–`Dec` (e.g., `Nov`, `May`, `Mar`) | Month of the browsing session |
| `OperatingSystems` | Integer | 1 through 8 | Client Operating System identifier |
| `Browser` | Integer | 1 through 13 | Client web browser identifier |
| `Region` | Integer | 1 through 9 | Geographic region identifier |
| `TrafficType` | Integer | 1 through 20 | Traffic channel / acquisition source |
| `VisitorType` | String | `Returning_Visitor`, `New_Visitor`, `Other` | Shopper relationship history |
| `Weekend` | Boolean | `True`, `False` | Whether session occurred on Saturday/Sunday |

### Target Feature (Binary)
| Column | Type | Values | Description |
| :--- | :---: | :---: | :--- |
| `Revenue` | Boolean | `True`, `False` | Purchase completed (`True`) or abandoned (`False`) |

---

## 4. How to Acquire the Dataset If Missing
If `online_shoppers.csv` is not present, download it directly:
```bash
# Direct download from UCI mirror:
curl -o data/online_shoppers.csv https://raw.githubusercontent.com/datasciencedojo/datasets/master/online_shoppers_intention.csv
```
Or use the automated download feature in `src/data_loader.py`.
