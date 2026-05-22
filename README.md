# 🚲 Citi Bike Station Demand & Capacity Planning

> Machine Learning project for Óbuda University — forecasting bike demand, classifying high-risk stations, and prioritizing capacity expansions using full-year 2025 NYC trip data.

---

## Overview

Citi Bike operators face a constant rebalancing challenge: stations run empty during rush hours, overflow during off-peak times, and certain locations are chronically imbalanced. This project builds a three-task ML pipeline to make that problem tractable.

| Task | Type | Goal |
|------|------|------|
| **Demand Forecasting** | Regression | Predict departures 2–6 hours ahead per station |
| **Risk Classification** | Binary Classification | Flag high-risk stations before imbalance occurs |
| **Capacity Prioritization** | Ranking | Output an operator-ready station intervention list |

---

## Data

- **Source:** Citi Bike S3 public bucket (monthly ZIPs)
- **Coverage:** Full year 2025 — 12 months
- **Scale:** 1,956 unique stations · 10M+ hourly observations · ~24 GB raw data

**Pipeline:**
1. Download monthly ZIPs from Citi Bike S3
2. Parse CSVs with dtype pinning → save as Parquet
3. DuckDB SQL VIEW over all Parquet files (zero RAM load)
4. Aggregate to hourly station-level departures & arrivals
5. Estimate capacity = 95th percentile of peak hourly demand

**Train/Val/Test split (time-based):**

```
Jan 2025 ──────────────────────────── Dec 2025
│        TRAIN (75%)        │ VAL 12.5% │ TEST 12.5% │
```

---

## Feature Engineering

| Category | Features |
|----------|----------|
| **Lag features** | `dep_lag_1h`, `2h`, `3h`, `6h`, `12h`, `24h`, `48h`, `168h` |
| **Rolling stats** | 3h / 6h / 24h window mean & std (on `shift(1)` to prevent leakage) |
| **Cyclical time** | `hour_sin/cos`, `dow_sin/cos` — preserves circular structure |
| **Flow & capacity** | `net_flow`, `cum_net_flow`, `demand_ratio` |

> **Performance note:** 8-core multiprocessing `Pool` for per-station lag/rolling computation — significantly faster than sequential `groupby` on 10M+ rows.

---

## Task 1 — Demand Forecasting

**Model:** LightGBM Regressor  
**Target:** Average departures 2–6 hours ahead

```
n_estimators: 300 (early stopping @ 30)
num_leaves:   31
learning_rate: 0.10
subsample / colsample_bytree: 0.5
```

**Results:**

| Split | MAE | RMSE |
|-------|-----|------|
| Validation | 1.538 | 2.813 |
| Test | 1.518 | 2.796 |

Lag features dominate importance — `dep_lag_1h` and `dep_lag_24h` are the strongest signals. No overfitting between val and test.

---

## Task 2 — Risk Classification

**Model:** LightGBM Classifier  
**Label:** A station is flagged high-risk if **any** of these conditions hold:
- Departures ≥ 75th percentile (near-empty risk)
- Demand ratio ≥ 0.80 (near-capacity)

> ⚠️ **Anti-leakage:** `net_flow`, `demand_ratio`, and `cum_net_flow` are excluded from classifier features — they derive directly from the label definition.

**Results (threshold = 0.56, tuned on val):**

| Metric | Score |
|--------|-------|
| Accuracy | 84.98% |
| F1 Macro | 0.822 |
| F1 (Risk=1) | 0.751 |

Threshold tuning on the validation set lifted F1(risk=1) by ~4%.

---

## Task 3 — Capacity Prioritization

Stations are ranked by a composite score combining four signals:

```
Score = 0.35 × norm(avg_demand)
      + 0.35 × norm(risk_freq)
      + 0.20 × norm(avg_risk_prob)
      + 0.10 × norm(drain_score)
```

| Component | Weight | Description |
|-----------|--------|-------------|
| Avg Predicted Demand | 35% | Mean hourly departures from Task 1 |
| Risk Frequency | 35% | % of hours flagged high-risk by Task 2 |
| Avg Risk Probability | 20% | Mean predicted probability of high-risk |
| Chronic Drain Score | 10% | Normalized negative average net flow |

**Outputs:**
- `station_priority_ranking.csv` — full ranked list
- Bar chart: top 20 stations by composite score
- Scatter: demand vs. risk frequency, color-coded by score

**Top findings:** Stations `5788` (score: 0.909) and `5779` (score: 0.837) are the most critical bottlenecks — requiring immediate structural dock expansion.

---

## Key Insights

**Time patterns dominate** — Lag features (1h, 24h, 168h) and rolling averages explain most variance. Demand is highly cyclical by hour and day-of-week.

**Imbalance is structural** — High-risk stations cluster near transit hubs and tourist zones. Chronic net flow drain identifies stations that persistently lose bikes regardless of time of day.

**Scalable pipeline** — DuckDB + Parquet + multiprocessing: 10M+ rows processed efficiently on a laptop with limited RAM. Production-ready architecture.

**Actionable output** — The composite score translates ML predictions into an operator-ready ranked list — not just predictions, but a real decision support tool.

---

## Stack

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![LightGBM](https://img.shields.io/badge/LightGBM-gradient%20boosting-green)
![DuckDB](https://img.shields.io/badge/DuckDB-analytical%20SQL-yellow)
![scikit-learn](https://img.shields.io/badge/scikit--learn-metrics-orange)
![Pandas](https://img.shields.io/badge/Pandas-dataframes-lightblue)

- **Python** — core language
- **DuckDB** — analytical SQL over Parquet without loading into RAM
- **LightGBM** — gradient boosting for both regression and classification
- **Pandas / NumPy** — data manipulation and feature engineering
- **Multiprocessing** — 8-core parallel lag/rolling computation
- **scikit-learn** — metrics, confusion matrix, threshold tuning
- **Matplotlib** — visualizations

---

## Project Structure

```
citibike-ml/
├── citibike-project-v1.ipynb   # Full pipeline notebook
├── data/
│   ├── raw/                    # Monthly ZIPs (not tracked)
│   └── parquet/                # Processed Parquet files
├── outputs/
│   └── station_priority_ranking.csv
└── README.md
```

---

## Author

**Arzuman Abbasov**  
Machine Learning · Óbuda University · Budapest, Hungary · 2025
