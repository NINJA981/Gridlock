# 📉 Gridlock — Traffic Demand Prediction Engine

**A Machine Learning Pipeline for Spatiotemporal Traffic-Demand Forecasting** — built for data science competition environments with strict temporal validation constraints.

[![Python](https://img.shields.io/badge/Python-3.14+-3776AB?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-green)](https://lightgbm.readthedocs.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2.0-blue)](https://xgboost.readthedocs.io)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-yellow)](https://catboost.ai)

---

## 📌 Problem Overview & Validation Seams

Traffic demand prediction across geographical regions often suffers from spatial leakages when using standard random K-Fold cross-validation. In real-world deployments and competitions:
- Training dataset covers prior complete temporal frames (e.g., Day 48).
- Test dataset presents early timestamp slices (e.g., morning hours of Day 49) to predict remaining hours cold.
- Unseen geohashes in the test set require spatial fallback heuristics.

### Solution Architecture
```mermaid
flowchart TB
    subgraph Data["Spatiotemporal Ingestion"]
        Raw["Raw Demand Telemetry"]
        Geo["Geohash Extraction & Prefix Mapping"]
        Lag["Lagged Features & Rolling Windows"]
    end

    subgraph Split["Validation Strategy"]
        Train["Temporal Train Split (Day 48)"]
        Val["Temporal Holdout Split (Day 49 Slices)"]
    end

    subgraph Models["Stacked Ensemble Models"]
        LGBM["LightGBM Regressor"]
        XGB["XGBoost Regressor"]
        CAT["CatBoost Regressor"]
        HGB["HistGradientBoostingRegressor"]
        ET["ExtraTreesRegressor"]
    end

    subgraph Stacking["Meta Learning Layer"]
        Meta["Ridge / ElasticNet Stacker"]
        Pred["Final R² Optimized Predictions"]
    end

    Raw --> Geo --> Lag
    Lag --> Train & Val
    Train --> LGBM & XGB & CAT & HGB & ET
    LGBM & XGB & CAT & HGB & ET --> Meta
    Meta --> Pred
```

---

## ⚡ Key Technical Highlights

1. **Temporal Cross-Validation**: Replaced leaking K-Fold splits with strict time-series boundary validation (Day 48 train → Day 49 test) to prevent over-optimistic performance metrics.
2. **Geohash Encoding & Fallbacks**: Extracted spatial signals using geohashes as categorical and target-encoded features. Added prefix-matching fallback routines for unseen test geohashes.
3. **Stacked Ensemble**: Combined predictions from `LightGBM`, `CatBoost`, `XGBoost`, `ExtraTrees`, and `HistGradientBoosting` via a meta-regressor, achieving high $R^2$ scores and low RMSE.
4. **Model Explainability**: Utilized `SHAP` (SHapley Additive exPlanations) values to quantify feature importance across spatial and temporal lags.

---

## 🛠 Tech Stack

- **Core**: Python 3.14+, `uv` package manager
- **Data Engineering**: `pandas`, `numpy`
- **Machine Learning**: `scikit-learn`, `LightGBM`, `XGBoost`, `CatBoost`
- **Interpretability & Visualization**: `SHAP`, `matplotlib`, `seaborn`

---

## 🚀 Quickstart

### Prerequisites
Install [uv](https://github.com/astral-sh/uv) or standard Python 3.14+.

```bash
# Clone the repository
git clone https://github.com/NINJA981/Gridlock.git
cd Gridlock

# Install dependencies with uv
uv sync
```

### Running the Pipeline
```bash
# Execute the full training & prediction script
python solution.py
```

---

<div align="center">
  <sub>Maintained by <a href="https://github.com/NINJA981">NINJA981</a></sub>
</div>
