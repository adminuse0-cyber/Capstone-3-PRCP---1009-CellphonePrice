# PRCP-1009: End-to-End Mobile Phone Price Range Classification & Business Strategy Analytics

**Project ID:** `PRCP-1009-CellphonePrice`  
**Domain:** Consumer Electronics, Telecom Hardware & Competitive Pricing Strategy  
**Dataset:** `datasets_11167_15520_train.csv` (2,000 smartphones, 20 hardware specifications + `price_range`)  
**Target Variable:** `price_range` (`0` = Low Cost, `1` = Medium Cost, `2` = High Cost, `3` = Very High Cost)

---

## 1. Business Overview & Objective

A new smartphone manufacturer ("Bob's Mobile Startup") competing against established brands such as **Apple** and **Samsung** needs a reliable pricing benchmark so devices are neither overpriced for their hardware nor underpriced at the expense of gross margin.

This project builds a reproducible, leakage-free machine learning and analytics workflow to:
1. Audit and clean smartphone hardware data, including domain-specific physical anomalies (`sc_w == 0`, `px_height == 0`).
2. Perform exploratory data analysis, distribution diagnostics, correlation analysis, and non-parametric hypothesis testing.
3. Train, cross-validate, optimize, and evaluate multi-class classifiers (`0–3`) using `scikit-learn` pipelines.
4. Translate model insights into hardware tier blueprints and Bill-of-Materials (BOM) pricing strategy.

---

## 2. Dataset & Specification Dictionary (21 Columns)

| Column | Type | Unit / Scale | Description |
| :--- | :--- | :--- | :--- |
| `battery_power` | `int64` | `mAh` | Battery energy capacity (`501 – 1,998 mAh`) |
| `blue` | `int64` | `0 / 1` | Bluetooth support (`1` = Yes, `0` = No) |
| `clock_speed` | `float64` | `GHz` | Microprocessor clock speed (`0.5 – 3.0 GHz`) |
| `dual_sim` | `int64` | `0 / 1` | Dual SIM support (`1` = Yes, `0` = No) |
| `fc` | `int64` | `MP` | Front camera resolution (`0 – 19 MP`) |
| `four_g` | `int64` | `0 / 1` | 4G support (`1` = Yes, `0` = No) |
| `int_memory` | `int64` | `GB` | Internal memory (`2 – 64 GB`) |
| `m_dep` | `float64` | `cm` | Mobile depth / thickness (`0.1 – 1.0 cm`) |
| `mobile_wt` | `int64` | `g` | Weight of mobile phone (`80 – 200 g`) |
| `n_cores` | `int64` | `1 – 8` | Number of processor cores |
| `pc` | `int64` | `MP` | Primary (rear) camera resolution (`0 – 20 MP`) |
| `px_height` | `int64` | `px` | Pixel resolution height (`0 – 1,960 px`) |
| `px_width` | `int64` | `px` | Pixel resolution width (`500 – 1,998 px`) |
| `ram` | `int64` | `MB` | Random Access Memory (`256 – 3,998 MB`) |
| `sc_h` | `int64` | `cm` | Screen height (`5 – 19 cm`) |
| `sc_w` | `int64` | `cm` | Screen width (`0 – 18 cm`) |
| `talk_time` | `int64` | `hrs` | Longest battery life on a single charge (`2 – 20 hrs`) |
| `three_g` | `int64` | `0 / 1` | 3G support (`1` = Yes, `0` = No) |
| `touch_screen` | `int64` | `0 / 1` | Touch screen support (`1` = Yes, `0` = No) |
| `wifi` | `int64` | `0 / 1` | Wi-Fi support (`1` = Yes, `0` = No) |
| `price_range` | `int64` | `0 – 3` | Target price bracket (`0` Low, `1` Medium, `2` High, `3` Very High) |

---

## 3. Key EDA & Data Integrity Findings (Sections 1–3.5)

* **Dataset Size & Memory:** `2,000` rows by `21` columns (`328.25 KB` in memory), all verified numeric with `0` explicit `NaN`s and `0` exact duplicate rows.
* **Target Balance:** Exact uniform balance of `500` devices (`25.00%`) per price tier (`0`, `1`, `2`, `3`).
* **Physical Anomalies Identified:**
  * `sc_w == 0`: **180 rows (`9.00%`)** — physically impossible zero screen width; treat as missing and impute within training folds.
  * `px_height == 0`: **2 rows (`0.10%`)** — physically impossible zero vertical pixel resolution; treat as missing and impute within training folds.
  * `fc == 0` (**474 rows / `23.70%`**) and `pc == 0` (**101 rows / `5.05%`**): retained as valid basic/entry-level camera configurations.
* **Distributional Profile:** Core continuous metrics like `ram`, `battery_power`, `int_memory`, `mobile_wt`, and `px_width` are nearly symmetric/uniform with negative excess kurtosis, while `fc` (`skew = 1.02`), `px_height` (`skew = 0.666`), and `sc_w` (`skew = 0.634`) are moderately right-skewed.
* **Connectivity Parity:** Binary features (`blue`, `dual_sim`, `four_g`, `three_g`, `touch_screen`, `wifi`) show relatively consistent adoption across price tiers.

---

## 4. Planned Modeling & Strategy Architecture (Sections 4–8)

* **Leakage-Free Preprocessing & Feature Engineering:** Stratified `80/20` train-test split, custom `BaseEstimator`/`TransformerMixin` feature engineering (`total_pixels`, `screen_area_cm2`, `screen_diagonal_in`, `ppi_density`, `ram_battery_index`, `camera_total_mp`, `connectivity_score`), and fold-safe scaling (`RobustScaler`).
* **Multi-Classifier Benchmarking & Tuning:** Stratified 5-fold cross-validation and `GridSearchCV` across 8 model families (`LogisticRegression`, `KNeighborsClassifier`, `SVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`, `GradientBoostingClassifier`, plus comparative/calibrated evaluation).
* **Evaluation Metrics:** Accuracy, Macro Precision, Macro Recall, Macro F1-Score, One-vs-Rest ROC-AUC, Log-Loss, Brier Score, Confusion Matrix / Ordinal Error Analysis, and Permutation Feature Importance.
* **Business & Inference Layer:** Tier-by-tier hardware blueprint (`0` to `3`), cost-engineering trade-offs, and an input-validated pricing estimation helper.

---

## 5. Repository Structure & How to Run

```text
PRCP-1009-CellphonePrice/
├── datasets_11167_15520_train.csv   # Input dataset (or auto-resolved / zip-extracted)
├── PRCP-1009_Cellphone_Price.ipynb  # Main analysis & modeling notebook
└── README.md                        # Project documentation
