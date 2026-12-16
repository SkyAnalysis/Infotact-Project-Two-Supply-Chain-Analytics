# Supply Chain Analytics: Demand Forecasting & Anomaly Detection

Time-series pipeline that forecasts product demand and flags supply chain anomalies (viral demand spikes, supplier delays, warehouse dispatch issues) across five retail categories, built for the Infotact Data Analytics Internship (Project 3).

## ⚙️ Project Type Flags
- [x] Exploratory Data Analysis (EDA)
- [ ] SQL Analysis / Querying
- [x] Dashboard / Data Visualization
- [x] Data Pipeline / ETL
- [x] Predictive Modelling / Machine Learning
- [x] Data Cleaning / Wrangling
- [x] End-to-End (multiple of the above)

## Table of Contents
- [Project Overview](#1-project-overview)
- [Objectives](#2-objectives)
- [Project Scope & Tools](#3-project-scope--tools)
- [Repository Structure](#4-repository-structure)
- [Data Workflow](#5-data-workflow)
- [Data Model & Schema](#6-data-model--schema)
- [Analysis & Metrics](#7-analysis--metrics)
- [Key Insights](#8-key-insights)
- [Recommendations](#9-recommendations)
- [Assumptions & Limitations](#10-assumptions--limitations)
- [Future Enhancements](#11-future-enhancements)
- [Deliverables](#12-deliverables)
- [Author](#13-author)

## 1. Project Overview

**Context:** Retail and manufacturing supply chains lose money in both directions, overestimating demand ties up capital in excess inventory, underestimating it causes stockouts and lost sales. Anomalies like sudden demand spikes or supplier delays often go undetected until the financial damage is already visible in the numbers.

**Problem Statement:** Build a pipeline that forecasts 90-day product demand per category and automatically flags anomalous days in the sales/inventory data, without generating so many false alerts that the flags become noise.

**Approach:** Cleaned and decomposed 2 years of daily sales/inventory data per category, tested three anomaly detection methods (Z-score, IQR, Isolation Forest) against both raw and decomposition-residual signals, then benchmarked a moving-average baseline against ARIMA and Facebook Prophet for demand forecasting.

**Outcome:** Prophet outperformed both the baseline and ARIMA on the Electronics category (22.8% MAPE vs. 27.7% and 28.1% respectively), and detecting anomalies on decomposition residuals, rather than raw sales, substantially cut false positives during seasonal peaks like Black Friday. All of this was packaged into an interactive Streamlit app with a category selector, an adjustable forecast confidence interval, and anomaly markers overlaid on the historical chart.

## 2. Objectives

- **Primary Objective:** Forecast 90-day demand per product category with a measurably better error rate than a naive baseline.
- **Secondary Objective 1:** Detect anomalous sales/inventory days automatically, distinguishing genuine anomalies from expected seasonal spikes.
- **Secondary Objective 2:** Contextualize every flagged anomaly against holiday, promotion, and stockout data before treating it as a real issue.
- **Secondary Objective 3:** Package the winning forecast model into an interactive Streamlit app with user-adjustable controls.

## 3. Project Scope & Tools

### Scope
| Dimension | Details |
|---|---|
| In Scope | Daily sales, pricing, and inventory data across 5 product categories: Electronics, Apparel, Home & Kitchen, Sporting Goods, Beauty & Personal Care |
| Out of Scope | Multi-warehouse/regional breakdowns, supplier-level cost modeling, live data ingestion |
| Time Period | 2024-01-01 to 2025-12-31 (2 years, daily grain) |
| Granularity | One row per product category per day |

### Tools & Technologies
| Category | Tool(s) Used |
|---|---|
| Data Storage | CSV (`data/`, gitignored) |
| Data Processing | Python, Pandas |
| Analysis | Pandas, NumPy, statsmodels |
| Modelling | statsmodels (ARIMA), Prophet, scikit-learn (Isolation Forest) |
| Visualization | Matplotlib |
| App / Deployment | Streamlit, Streamlit Community Cloud |
| Version Control | Git / GitHub |
| Documentation | Markdown |

## 4. Repository Structure

```
supply-chain-analytics/
│
├── data/
│   └── raw/                       # supply_chain_daily_sales.csv (gitignored, see README note below)
│
├── notebooks/
│   ├── week1_preprocessing.ipynb
│   ├── week2_anomaly_detection.ipynb
│   └── week3_forecasting.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py           # prepare_category()
│   ├── anomaly_detection.py       # zscore/iqr/isoforest + residual_anomalies(), inventory_anomalies()
│   └── forecasting.py             # baseline / ARIMA / Prophet forecast functions
│
├── visuals/
│   └── decomposition_*.png        # trend/seasonal/residual charts per category
│
├── docs/
│   └── data_dictionary.md
│
├── app.py                         # Streamlit app (Week 4)
├── requirements.txt
├── .gitignore
└── README.md
```

> Raw data is excluded via `.gitignore`. To reproduce it, generate a synthetic dataset following the same schema (see Section 6), or request the data source separately. Note: deploying `app.py` to Streamlit Community Cloud requires the data file to be reachable by the app, see the Deployment section below for how this is handled without committing raw data to the repo.

## 5. Data Workflow

```
Raw daily sales/inventory logs (CSV, per category)
      ↓
Datetime indexing + calendar reindexing (fills missing days)
      ↓
Time-based interpolation of missing values
      ↓
Seasonal decomposition (trend / seasonal / residual) via statsmodels
      ↓
Anomaly detection (Z-score, IQR, Isolation Forest) on raw + residual signals
      ↓
Chronological train/test split → Baseline / ARIMA / Prophet forecasting
      ↓
MAPE / RMSE evaluation + visual comparison
      ↓
Prophet + anomaly detection wrapped into a Streamlit app (category dropdown,
confidence interval slider, 90-day forecast chart, anomaly markers)
```

- **Source:** Daily sales, pricing, and inventory logs per product category.
- **Ingestion:** Loaded via `pandas.read_csv`, filtered per category.
- **Cleaning:** Calendar reindexed to guarantee every date is present; missing values filled with time-weighted interpolation (`interpolate(method="time")`).
- **Transformation:** Seasonal decomposition split each series into trend, weekly seasonal, and residual components; residuals were used as a cleaner anomaly-detection signal than raw values.
- **Analysis:** Statistical anomaly detection (Z-score, IQR, Isolation Forest) cross-checked against `is_holiday`/`is_promotion`/`stockout_flag`; forecasting benchmarked across three model types.
- **Output:** MAPE/RMSE comparison tables, decomposition and forecast visualizations, a set of reusable functions in `src/`, and an interactive Streamlit app (`app.py`) that surfaces the forecast and anomaly detection to a non-technical user.

### Deployment

The app is deployed on **Streamlit Community Cloud**:

1. `app.py`, `src/`, and `requirements.txt` are pushed to this repository.
2. On [share.streamlit.io](https://share.streamlit.io), the repo is connected with `app.py` set as the entry point.
3. Streamlit Cloud installs `requirements.txt` and serves the app automatically on push, no manual redeploy step.

**To run locally:**
```bash
pip install -r requirements.txt
streamlit run app.py
```
Opens at `http://localhost:8501`.

**Data access note:** raw data is excluded from version control per this project's `.gitignore` policy. For local development, place `supply_chain_daily_sales.csv` in `data/` (not tracked by git). For the deployed version, the app reads the dataset from [external storage location / Streamlit secrets, update once finalized] rather than a committed CSV, keeping raw data out of the repository while still letting the hosted app function.

**Live app:** [add Streamlit Cloud URL once deployed]

## 6. Data Model & Schema

**Dataset:** `supply_chain_daily_sales.csv`

| Field Name | Data Type | Description | Example Value |
|---|---|---|---|
| date | date | Calendar day | 2025-11-28 |
| product_category | string | One of 5 tracked categories | Electronics |
| units_sold | float | Units sold that day | 214 |
| unit_price | float | Average selling price that day | 184.32 |
| starting_inventory | float | Inventory at start of day | 1420 |
| units_received | float | Units received from supplier that day | 0 |
| ending_inventory | float | Inventory at end of day | 1206 |
| warehouse_dispatch_units | float | Units physically dispatched | 216 |
| is_holiday | boolean | Falls on a fixed public holiday | True |
| holiday_name | string | Name of holiday, if applicable | Black Friday |
| is_promotion | boolean | Falls inside a seasonal demand window | True |
| promotion_name | string | Name of the seasonal window | Black Friday / Cyber Monday |
| stockout_flag | boolean | Demand exceeded available inventory | False |

**Row count (approx.):** 3,655 rows (5 categories × 731 days)
**Date range:** 2024-01-01, 2025-12-31
**Key relationship:** One time series per `product_category`; no cross-table joins required.

*(ERD section omitted, single flat table, no relational schema.)*

## 7. Analysis & Metrics

### Analytical Approach
Exploratory and pipeline-building work: decomposing each category's time series to understand trend/seasonality, then testing detection and forecasting methods empirically against known conditions in the data (holidays, promotions, stockouts) rather than assuming one method would work out of the box.

### Key Metrics Defined
| Metric | Plain-Language Definition | Why It Matters |
|---|---|---|
| MAPE | Average forecast error as a % of actual demand | Easy to communicate forecast accuracy to non-technical stakeholders |
| RMSE | Average forecast error in raw units, penalizing large misses more | Flags models that are usually close but occasionally wildly wrong |
| Anomaly flag rate | % of days flagged as anomalous by a detection method | Balances catching real issues against "alert fatigue" |

### Methods Used
- Time-based interpolation for missing values
- Seasonal decomposition (additive model, 7-day period) via `statsmodels`
- Z-score and IQR outlier detection, run on both raw values and decomposition residuals
- Isolation Forest anomaly detection (unsupervised, `contamination=0.02`)
- Chronological train/test split (90-day holdout)
- Baseline moving-average, ARIMA(2,1,2), and Prophet (weekly + yearly seasonality) forecasting

## 8. Key Insights

**Insight 1: Detecting anomalies on raw sales flags legitimate seasonal spikes as false positives.**
Z-score, IQR, and Isolation Forest all flagged the Black Friday period as anomalous when run on raw `units_sold`, IQR alone produced 53 flags, most of them false positives, because a real seasonal spike looks statistically identical to a genuine problem without context.

**Insight 2: Detecting on decomposition residuals cuts false positives substantially.**
Running the same Z-score method on the seasonal decomposition's residual component (trend and weekly seasonality already removed) dropped flagged days from 20 to 14 while keeping true-positive detection rate stable, Black Friday stopped looking anomalous once its "expected" seasonal size was accounted for.

**Insight 3: Sales-based detection alone misses supplier-delay anomalies.**
Supplier delays don't spike sales, they cause inventory to drain toward zero as restocks are delayed. Sales-only detection caught only 2 of 8 known supplier-delay events in a test category; adding an inventory/stockout-based check caught 3 of 8, showing sales and inventory signals need to be monitored separately, not folded into one detector.

**Insight 4: Prophet outperforms both a naive baseline and ARIMA for this data.**
On the Electronics category, Prophet achieved 22.8% MAPE and 80.0 RMSE over a 90-day holdout (which included Black Friday), versus 27.7% MAPE / 132.1 RMSE for the moving-average baseline and 28.1% MAPE / 138.2 RMSE for ARIMA(2,1,2), consistent with Prophet being the only model explicitly configured to capture yearly seasonality.

**Insight 5: Per-category, per-parameter caching is necessary for the app to feel responsive.**
Retraining Prophet from scratch on every widget interaction (Streamlit reruns the full script on each change) made the app noticeably slow. Caching the forecast function per unique combination of category, confidence interval, and horizon (`@st.cache_data`) means only genuinely new inputs trigger retraining, switching back to a previously viewed category or confidence level is instant.

## 9. Recommendations

| Priority | Recommendation | Based On | Suggested Owner |
|---|---|---|---|
| High | Run anomaly detection on decomposition residuals, not raw values, for all 5 categories | Insight 2 | Data Analyst / Intern |
| High | Keep Prophet as the app's forecasting model; do not swap in ARIMA or moving average for production use | Insight 4 | Data Analyst / Intern |
| Medium | Add a dedicated inventory/stockout-based anomaly check alongside sales-based detection | Insight 3 | Data Analyst / Intern |
| Medium | Move raw data to external storage (e.g. cloud bucket or GitHub Release asset) so the deployed app doesn't require a committed CSV | Insight 5 / Section on Deployment | Data Analyst / Intern |
| Low | Explore `auto_arima` for automated (p,d,q) tuning as a stronger ARIMA baseline, for comparison purposes only | Insight 4 | Data Analyst / Intern |

## 10. Assumptions & Limitations

### Assumptions
- Weekly seasonality period (7 days) applies uniformly across all 5 categories.
- A flat 90-day holdout window is representative enough to compare models fairly, despite containing a major seasonal event (Black Friday).
- Isolation Forest's `contamination=0.02` is a reasonable estimate of the true anomaly rate; not independently derived from the data.

### Limitations
- Detailed anomaly detection tuning (Insight 1,3) and model comparison (Insight 4) were validated in depth on one category (Electronics) as a proof of pipeline; full validation across all 5 categories is in progress.
- No external/exogenous variables (e.g. actual holiday calendars beyond fixed dates, competitor pricing, macroeconomic indicators) were incorporated into forecasting.
- ARIMA order (2,1,2) was manually chosen rather than searched, a tuned ARIMA could narrow the gap with Prophet.
- Dataset used for this internship project is synthetic; real-world data will likely have messier missingness patterns and less clean seasonality.
- The deployed app currently loads data from a local CSV path; production use would need a proper data pipeline (database or cloud storage) rather than a flat file.
- No automated tests exist for `app.py` beyond manual verification of widget interactions; a CI check (e.g. Streamlit's `AppTest`) would catch regressions before deployment.

## 11. Future Enhancements

- [ ] Extend anomaly detection and forecasting validation to all 5 categories with a single comparison table (currently validated in depth on Electronics)
- [ ] Automated ARIMA order search via `auto_arima` for a fairer baseline comparison
- [ ] Move raw data out of local CSV into external storage for a cleaner deployed-app data pipeline
- [ ] Add authentication or rate-limiting if the app is shared beyond internal review
- [ ] Add a downloadable CSV/PDF export of the forecast from within the app

## 12. Deliverables

| Deliverable | Description | Location |
|---|---|---|
| Cleaned dataset pipeline | `prepare_category()`, datetime indexing, calendar reindex, interpolation | `src/preprocessing.py` |
| Anomaly detection functions | Z-score, IQR, Isolation Forest implementations | `src/anomaly_detection.py` |
| Forecasting functions | Baseline, ARIMA, Prophet implementations | `src/forecasting.py` |
| Decomposition visuals | Trend/seasonal/residual charts per category | `visuals/decomposition_*.png` |
| Week 1,3 notebooks | Preprocessing, anomaly detection, forecasting walkthroughs | `notebooks/` |
| Streamlit app | Interactive forecast + anomaly dashboard, category dropdown, confidence interval slider, forecast horizon slider, anomaly markers on chart | `app.py` |
| App dependencies | Pinned package list for local/cloud deployment | `requirements.txt` |
| Live deployed app | Hosted, publicly accessible version | *[Streamlit Cloud URL, add once deployed]* |

## 13. Author

Godwin Thompson (Sky)
Data Analytics Intern, Infotact Solutions & Co., Data Analytics Training Programme, Bliss Analytics

- 💼 GitHub: SkyAnalysis

*Last updated: July 2026*
