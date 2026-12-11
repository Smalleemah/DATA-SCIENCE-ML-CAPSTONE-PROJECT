# End-to-End Machine Learning Capstone Projects

This repository contains two complete, end-to-end supervised machine learning solutions covering exploratory data analysis (EDA), domain-driven feature engineering, leakage-free preprocessing pipelines, group-aware cross-validation, hyperparameter and threshold optimization, and model interpretation.

---

## Project 1: Climate-Sensitive Mortality Prediction (Uganda, 2007–2022)
* **Objective:** Predict whether a recorded mortality event is climate-sensitive (`is_climate_sensitive = 1`) or non-climate-sensitive (`0`) using demographic, settlement, spatial, and daily meteorological records (`3,146` labeled training records; `250` test records).
* **Methodology & Key Engineering:**
  * Excluded high-cardinality village names (`location`) and validated models using **5-Fold Spatial Group Cross-Validation** grouped by `location` to prevent village-level leakage across unseen districts.
  * Engineered `23` features including epidemiological age vulnerability brackets (`is_infant_0`, `is_under_5`, `age_bracket`), cyclical calendar encodings (`month_sin`, `month_cos`), rainy-season flags, diurnal temperature range (`max - min`), and log-transformed precipitation.
* **Key Results (`Tuned RandomForestClassifier`):**
  * **Out-of-Fold ROC-AUC:** `0.82` | **PR-AUC:** `0.89`
  * **Calibrated Decision Threshold (`0.36`):** Achieved **`94.2%` Recall** (`1,929` of `2,047` climate-sensitive deaths detected) and `72.5%` Precision, prioritizing high sensitivity for public health early-warning alerts.
  * **Top Predictors:** `age`, `year`, `age_bracket`, `is_under_5`, and `diurnal_temp_range`.

---

## Project 2: Mobile Money Liquidity Stress Prediction
* **Objective:** Predict whether a mobile money customer will experience liquidity stress within the next 30 days (`liquidity_stress_next_30d = 1`) using customer profile data, 90-day activity rates, and 6-month longitudinal transaction and wallet balance histories (`M1` most recent to `M6` oldest across `40,000` training snapshots and `30,000` test snapshots).
* **Methodology & Key Engineering:**
  * Grouped `40,000` training snapshots into **`10,000` unique customer profiles** (4 snapshots per customer) and applied **Customer-Grouped Cross-Validation** to eliminate multi-snapshot data leakage.
  * Engineered longitudinal financial trajectory features capturing the **`M4 → M3` balance cliff**, recent-vs-historical balance ratios (`bal_ratio_recent_vs_older`), cash withdrawal surges (`wd_surge_ratio`), deposit drops (`dep_drop_ratio`), and monthly net cash burn (`net_flow_recent_3m`, `net_flow_shift`).
* **Key Results (`Tuned HistGradientBoostingClassifier`):**
  * **Out-of-Fold ROC-AUC:** `0.9034` | **PR-AUC:** `0.6930` (over `4.6×` the `15.0%` baseline prevalence)
  * **Calibrated Decision Threshold (`0.36`):** Achieved **`0.6238` F1-Score** (`64.2%` Precision, `60.7%` Recall) and **`89.0%` overall accuracy**.
  * **Top Predictors:** `bal_ratio_recent_vs_older`, `wd_surge_ratio`, `net_flow_recent_3m`, `net_flow_shift`, and monthly cash inflows (`m1`–`m3`).

---

## Tools & Libraries Used
* **Python 3** (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`)
