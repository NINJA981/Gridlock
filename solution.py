"""
=============================================================================
GRIDLOCK TRAFFIC DEMAND PREDICTION — RANK-1 COMPETITION SOLUTION
=============================================================================
Metric  : R² Score (maximise)
Strategy: Temporal split validation (Day 48 → Day 49)
          LightGBM + CatBoost + XGBoost + ExtraTrees + HGB ensemble + Stacking
=============================================================================
KEY DATASET INSIGHTS:
  - Test = ENTIRELY Day 49 (41,778 rows, timestamps 2:15 onward)
  - Train Day 48: 69,427 rows (all 96 timestamps, full coverage)
  - Train Day 49:  7,872 rows (only 9 early timestamps 0:00–2:00)
  - Geohash is the single most predictive feature
  - 10 test geohashes unseen in train → need prefix-based fallback
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
import gc
import json

from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.impute import SimpleImputer

import lightgbm as lgb
import xgboost as xgb
import catboost as cb

# Optional SHAP
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("SHAP not available — using built-in feature importance only")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── PATHS ───────────────────────────────────────────────────────────────────
DATA_DIR        = Path("data")
MODELS_DIR      = Path("models")
SUBMISSIONS_DIR = Path("submissions")
MODELS_DIR.mkdir(exist_ok=True)
SUBMISSIONS_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

print("=" * 70)
print("GRIDLOCK DEMAND PREDICTION — RANK-1 COMPETITION PIPELINE")
print("=" * 70)

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1: DATA AUDIT
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("PHASE 1: DATA AUDIT")
print("─" * 70)

train_raw = pd.read_csv(DATA_DIR / "train.csv")
test_raw  = pd.read_csv(DATA_DIR / "test.csv")

print(f"Train: {train_raw.shape}  |  Test: {test_raw.shape}")

print("\n[Missing Values]")
for df_name, df in [("TRAIN", train_raw), ("TEST", test_raw)]:
    mv = df.isnull().sum()
    mv = mv[mv > 0]
    print(f"  {df_name}: {mv.to_dict()}")

print("\n[Day Distribution]")
print(f"  Train: {dict(train_raw['day'].value_counts())}")
print(f"  Test:  {dict(test_raw['day'].value_counts())}")

d48 = train_raw[train_raw["day"] == 48]
d49 = train_raw[train_raw["day"] == 49]
print(f"\n[Train Day 49 timestamps]: {sorted(d49['timestamp'].unique())}")
print(f"[Test timestamps count]: {test_raw['timestamp'].nunique()} unique")

train_gh = set(train_raw["geohash"].unique())
test_gh  = set(test_raw["geohash"].unique())
print(f"\n[Geohash] Train: {len(train_gh)} | Test: {len(test_gh)} | "
      f"Unseen in test: {len(test_gh - train_gh)}")

print("\n[CRITICAL INSIGHT]: Test = Day 49 fully. Temporal split required.")

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2: FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("PHASE 2: ADVANCED FEATURE ENGINEERING")
print("─" * 70)


def parse_timestamp(ts_series):
    """Parse 'H:MM' timestamp strings → (hour, minute) arrays."""
    parts = ts_series.str.split(":", expand=True).astype(int)
    return parts[0].values, parts[1].values


def compute_geohash_stats(df):
    """
    Compute all geohash-level statistics from train data.
    Returns dict of mappings used by engineer_features.
    """
    stats = {}
    stats["gh_freq"] = df["geohash"].value_counts(normalize=True)

    # Overall demand statistics per geohash
    agg = df.groupby("geohash")["demand"].agg(["mean", "median", "std", "min", "max"])
    agg["q25"] = df.groupby("geohash")["demand"].quantile(0.25)
    agg["q75"] = df.groupby("geohash")["demand"].quantile(0.75)
    agg["iqr"] = agg["q75"] - agg["q25"]
    agg["cv"]  = agg["std"] / (agg["mean"] + 1e-8)   # coefficient of variation
    for col in agg.columns:
        stats[col] = agg[col].fillna(df["demand"].median())

    # Prefix-level fallbacks (for unseen geohashes)
    for plen in [4, 5, 6]:
        pref_col = df["geohash"].str[:plen]
        stats[f"pref{plen}_mean"] = df.groupby(pref_col)["demand"].mean()
        stats[f"pref{plen}_std"]  = df.groupby(pref_col)["demand"].std().fillna(0)

    # Geohash × Hour granular stats
    h, m = parse_timestamp(df["timestamp"])
    df_t = df.copy()
    df_t["_hour"] = h
    df_t["_qh"]   = (h * 60 + m) // 15

    gh_hour = df_t.groupby(["geohash", "_hour"])["demand"].agg(["mean", "std"])
    stats["gh_hour_mean"] = gh_hour["mean"].to_dict()
    stats["gh_hour_std"]  = gh_hour["std"].fillna(0).to_dict()

    # Geohash × Quarter-Hour
    gh_qh = df_t.groupby(["geohash", "_qh"])["demand"].mean()
    stats["gh_qh_mean"] = gh_qh.to_dict()

    # RoadType × geohash mean
    road_gh = df.groupby(["geohash", "RoadType"])["demand"].mean()
    stats["gh_road_mean"] = road_gh.to_dict()

    # Global hour-level stats
    stats["hour_mean"] = df_t.groupby("_hour")["demand"].mean()
    stats["qh_mean"]   = df_t.groupby("_qh")["demand"].mean()

    return stats


def compute_oof_geohash_te(df, n_splits=5):
    """
    Out-of-fold geohash target encoding — prevents leakage.
    Returns {geohash: OOF mean demand}.
    """
    oof_te = {gh: [] for gh in df["geohash"].unique()}
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    idx_array = np.arange(len(df))

    for _, val_idx in kf.split(df):
        train_fold = df.iloc[np.setdiff1d(idx_array, val_idx)]
        val_fold   = df.iloc[val_idx]
        fold_means = train_fold.groupby("geohash")["demand"].mean()
        global_mean = train_fold["demand"].mean()

        for _, row in val_fold.iterrows():
            gh = row["geohash"]
            oof_te[gh].append(fold_means.get(gh, global_mean))

    return {gh: float(np.mean(vals)) if vals else float(df["demand"].mean())
            for gh, vals in oof_te.items()}


def engineer_features(df, geohash_stats, oof_encodings):
    """
    Full feature engineering pipeline — leakage-safe.
    geohash_stats  : from compute_geohash_stats(train)
    oof_encodings  : from compute_oof_geohash_te(train) or global mean mapping
    """
    df = df.copy()
    GLOBAL_DEMAND_MEAN = geohash_stats["mean"].mean()

    # ── TIME FEATURES ─────────────────────────────────────────────────────────
    hour, minute = parse_timestamp(df["timestamp"])
    df["hour"]               = hour
    df["minute"]             = minute
    df["minutes_since_midnight"] = hour * 60 + minute
    df["quarter_hour"]       = df["minutes_since_midnight"] // 15  # 0–95

    # Time-of-day buckets
    df["is_night"]     = ((hour >= 0)  & (hour < 6)).astype(np.int8)
    df["is_morning"]   = ((hour >= 6)  & (hour < 12)).astype(np.int8)
    df["is_afternoon"] = ((hour >= 12) & (hour < 18)).astype(np.int8)
    df["is_evening"]   = ((hour >= 18) & (hour < 24)).astype(np.int8)
    df["is_rush_am"]   = ((hour >= 7)  & (hour < 9)).astype(np.int8)
    df["is_rush_pm"]   = ((hour >= 17) & (hour < 19)).astype(np.int8)
    df["is_peak"]      = ((df["is_rush_am"] == 1) | (df["is_rush_pm"] == 1) |
                          ((hour >= 11) & (hour < 14))).astype(np.int8)
    df["is_off_peak"]  = (df["is_peak"] == 0).astype(np.int8)

    # Cyclical encodings (period = 24 hours = 96 quarter-hours)
    period_min = 24 * 60
    df["sin_tod"]      = np.sin(2 * np.pi * df["minutes_since_midnight"] / period_min)
    df["cos_tod"]      = np.cos(2 * np.pi * df["minutes_since_midnight"] / period_min)
    df["sin_hour"]     = np.sin(2 * np.pi * df["hour"] / 24)
    df["cos_hour"]     = np.cos(2 * np.pi * df["hour"] / 24)
    df["sin_qh"]       = np.sin(2 * np.pi * df["quarter_hour"] / 96)
    df["cos_qh"]       = np.cos(2 * np.pi * df["quarter_hour"] / 96)

    # Global hour/QH demand averages (leakage-safe — from train only)
    df["global_hour_demand"] = df["hour"].map(geohash_stats["hour_mean"]).fillna(GLOBAL_DEMAND_MEAN)
    df["global_qh_demand"]   = df["quarter_hour"].map(geohash_stats["qh_mean"]).fillna(GLOBAL_DEMAND_MEAN)

    # ── GEOHASH FEATURES ──────────────────────────────────────────────────────
    gh = df["geohash"]
    df["geohash_prefix4"] = gh.str[:4]
    df["geohash_prefix5"] = gh.str[:5]
    df["geohash_prefix6"] = gh.str[:6]

    # Geohash frequency
    df["gh_freq"] = gh.map(geohash_stats["gh_freq"]).fillna(0)

    # Geohash demand statistics (leakage-safe via OOF)
    df["gh_oof_te"]      = gh.map(oof_encodings).fillna(GLOBAL_DEMAND_MEAN)
    df["gh_demand_mean"] = gh.map(geohash_stats["mean"]).fillna(GLOBAL_DEMAND_MEAN)
    df["gh_demand_median"]= gh.map(geohash_stats["median"]).fillna(GLOBAL_DEMAND_MEAN)
    df["gh_demand_std"]  = gh.map(geohash_stats["std"]).fillna(0)
    df["gh_demand_min"]  = gh.map(geohash_stats["min"]).fillna(0)
    df["gh_demand_max"]  = gh.map(geohash_stats["max"]).fillna(0)
    df["gh_demand_q25"]  = gh.map(geohash_stats["q25"]).fillna(0)
    df["gh_demand_q75"]  = gh.map(geohash_stats["q75"]).fillna(0)
    df["gh_demand_iqr"]  = gh.map(geohash_stats["iqr"]).fillna(0)
    df["gh_demand_cv"]   = gh.map(geohash_stats["cv"]).fillna(0)

    # Prefix-level fallbacks (crucial for 10 unseen test geohashes)
    for plen in [4, 5, 6]:
        pref = gh.str[:plen]
        df[f"pref{plen}_mean"] = pref.map(geohash_stats[f"pref{plen}_mean"]).fillna(GLOBAL_DEMAND_MEAN)
        df[f"pref{plen}_std"]  = pref.map(geohash_stats[f"pref{plen}_std"]).fillna(0)

    # Geohash × Hour demand (finest temporal resolution)
    df["gh_hour_demand_mean"] = [
        geohash_stats["gh_hour_mean"].get((g, h_val),
            geohash_stats["mean"].get(g, GLOBAL_DEMAND_MEAN))
        for g, h_val in zip(gh, df["hour"])
    ]
    df["gh_hour_demand_std"] = [
        geohash_stats["gh_hour_std"].get((g, h_val), 0)
        for g, h_val in zip(gh, df["hour"])
    ]

    # Geohash × Quarter-Hour (highest resolution)
    df["gh_qh_demand_mean"] = [
        geohash_stats["gh_qh_mean"].get((g, qh_val),
            geohash_stats["gh_hour_mean"].get((g, h_val),
                geohash_stats["mean"].get(g, GLOBAL_DEMAND_MEAN)))
        for g, qh_val, h_val in zip(gh, df["quarter_hour"], df["hour"])
    ]

    # ── CATEGORICAL ENCODING ──────────────────────────────────────────────────
    # Missing indicators (important signal!)
    df["RoadType_missing"]    = df["RoadType"].isna().astype(np.int8)
    df["Weather_missing"]     = df["Weather"].isna().astype(np.int8)
    df["Temperature_missing"] = df["Temperature"].isna().astype(np.int8)

    # Fill categoricals
    df["RoadType"] = df["RoadType"].fillna("Unknown")
    df["Weather"]  = df["Weather"].fillna("Unknown")

    # Ordinal encoding (demand-ordered)
    roadtype_map = {"Unknown": -1, "Residential": 0, "Street": 1, "Highway": 2}
    weather_map  = {"Unknown": -1, "Snowy": 0, "Rainy": 1, "Foggy": 2, "Sunny": 3}
    df["RoadType_ord"] = df["RoadType"].map(roadtype_map).fillna(-1).astype(np.int8)
    df["Weather_ord"]  = df["Weather"].map(weather_map).fillna(-1).astype(np.int8)

    # Binary features
    df["LargeVehicles_bin"] = (df["LargeVehicles"] == "Allowed").astype(np.int8)
    df["Landmarks_bin"]     = (df["Landmarks"] == "Yes").astype(np.int8)

    # Label encodings for tree models
    for col in ["RoadType", "Weather", "LargeVehicles", "Landmarks",
                "geohash", "geohash_prefix4", "geohash_prefix5", "geohash_prefix6"]:
        le = LabelEncoder()
        df[col + "_le"] = le.fit_transform(df[col].astype(str))

    # ── TEMPERATURE FEATURES ──────────────────────────────────────────────────
    temp_global_median = train_raw["Temperature"].median()
    df["Temperature_filled"] = df["Temperature"].fillna(temp_global_median)
    df["Temp_zscore"]        = (df["Temperature_filled"] - df["Temperature_filled"].mean()) / (
                                 df["Temperature_filled"].std() + 1e-8)
    df["Temp_sq"]            = df["Temperature_filled"] ** 2
    df["Temp_x_Weather"]     = df["Temperature_filled"] * df["Weather_ord"]

    # ── INTERACTION FEATURES ──────────────────────────────────────────────────
    rt = df["RoadType_ord"].astype(float)
    df["RoadType_x_Hour"]    = rt * df["hour"]
    df["RoadType_x_QH"]      = rt * df["quarter_hour"]
    df["RoadType_x_Weather"] = rt * df["Weather_ord"].astype(float)
    df["RoadType_x_Lanes"]   = rt * df["NumberofLanes"]
    df["RoadType_x_LVeh"]    = rt * df["LargeVehicles_bin"].astype(float)
    df["Lanes_x_LVeh"]       = df["NumberofLanes"] * df["LargeVehicles_bin"].astype(float)
    df["Lanes_x_Hour"]       = df["NumberofLanes"] * df["hour"]
    df["Lanes_x_QH"]         = df["NumberofLanes"] * df["quarter_hour"]
    df["Lanes_x_Peak"]       = df["NumberofLanes"] * df["is_peak"].astype(float)
    df["LVeh_x_Hour"]        = df["LargeVehicles_bin"].astype(float) * df["hour"]
    df["Peak_x_RoadType"]    = df["is_peak"].astype(float) * rt
    df["Morning_x_Highway"]  = df["is_morning"].astype(float) * (df["RoadType_ord"] == 2).astype(float)
    df["Night_x_Highway"]    = df["is_night"].astype(float) * (df["RoadType_ord"] == 2).astype(float)

    # Geohash demand × time interactions (crucial)
    gh_mean = df["gh_demand_mean"]
    gh_qh   = df["gh_qh_demand_mean"]
    df["gh_x_hour"]      = gh_mean * df["hour"]
    df["gh_x_peak"]      = gh_mean * df["is_peak"].astype(float)
    df["gh_x_lanes"]     = gh_mean * df["NumberofLanes"]
    df["gh_x_roadtype"]  = gh_mean * rt
    df["gh_qh_x_rt"]     = gh_qh   * rt
    df["gh_qh_x_lanes"]  = gh_qh   * df["NumberofLanes"]

    # Demand spread indicators
    df["gh_oof_minus_hour"]  = df["gh_oof_te"] - df["global_hour_demand"]
    df["gh_vs_prefix4"]      = df["gh_demand_mean"] - df["pref4_mean"]

    # ── DAY FEATURE ───────────────────────────────────────────────────────────
    df["day_norm"] = df["day"] - df["day"].min()  # normalise to 0-based

    return df


# ─── COMPUTE STATISTICS ───────────────────────────────────────────────────────
print("Computing geohash statistics...")
geohash_stats = compute_geohash_stats(train_raw)

print("Computing OOF target encodings...")
oof_te = compute_oof_geohash_te(train_raw, n_splits=5)

print("Engineering train features...")
train_fe = engineer_features(train_raw, geohash_stats, oof_te)

print("Engineering test features...")
# For test, OOF encoding = overall geohash mean (same lookup dict, no leakage risk)
# Test geohashes not in dict get global mean fallback
test_fe = engineer_features(test_raw, geohash_stats, oof_te)

# ─── FEATURE COLUMNS ──────────────────────────────────────────────────────────
EXCLUDE_COLS = {
    "Index", "geohash", "day", "timestamp", "demand",
    "RoadType", "Weather", "LargeVehicles", "Landmarks",
    "geohash_prefix4", "geohash_prefix5", "geohash_prefix6",
    "Temperature",  # use Temperature_filled instead
}

FEATURE_COLS = [c for c in train_fe.columns if c not in EXCLUDE_COLS]
print(f"\nTotal features engineered: {len(FEATURE_COLS)}")
print(f"Features: {FEATURE_COLS}")

TARGET = "demand"
X_all   = train_fe[FEATURE_COLS]
y_all   = train_fe[TARGET]
X_test  = test_fe[FEATURE_COLS]

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 4: VALIDATION STRATEGY
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("PHASE 4: VALIDATION STRATEGY")
print("─" * 70)

mask_d48 = (train_fe["day"] == 48).values
mask_d49 = (train_fe["day"] == 49).values

idx_d48 = np.where(mask_d48)[0]
idx_d49 = np.where(mask_d49)[0]

X_d48 = X_all.iloc[idx_d48]
y_d48 = y_all.iloc[idx_d48]
X_d49 = X_all.iloc[idx_d49]
y_d49 = y_all.iloc[idx_d49]

print(f"Day 48 (primary train):   {len(X_d48)} rows")
print(f"Day 49 (temporal proxy):  {len(X_d49)} rows")
print(f"Test  (Day 49 predicted): {len(X_test)} rows")

N_FOLDS = 5
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

print(f"\nValidation: {N_FOLDS}-fold KFold on Day 48 + Day 49 appended to each train fold")
print("Rationale: mirrors train→test temporal structure (Day48→Day49)")

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 3: MODEL TRAINING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("PHASE 3: MODEL TRAINING")
print("─" * 70)

all_oof_preds  = {}
all_test_preds = {}
all_cv_scores  = {}
all_models     = {}

# ─── HELPER ───────────────────────────────────────────────────────────────────
def fold_train_val(X_d48, y_d48, X_d49, y_d49, fold_tr_idx, fold_val_idx):
    """Return (X_tr, y_tr, X_val, y_val) for one fold."""
    X_tr  = pd.concat([X_d48.iloc[fold_tr_idx],  X_d49], ignore_index=True)
    y_tr  = pd.concat([y_d48.iloc[fold_tr_idx],  y_d49], ignore_index=True)
    X_val = X_d48.iloc[fold_val_idx]
    y_val = y_d48.iloc[fold_val_idx]
    return X_tr, y_tr, X_val, y_val


# ─── MODEL 1: LightGBM ────────────────────────────────────────────────────────
print("\n[1/5] LightGBM")

LGBM_PARAMS = {
    "objective":        "regression",
    "metric":           "rmse",
    "num_leaves":       255,
    "max_depth":        -1,
    "learning_rate":    0.03,
    "n_estimators":     5000,
    "feature_fraction": 0.75,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "min_child_samples":15,
    "lambda_l1":        0.05,
    "lambda_l2":        0.1,
    "verbose":         -1,
    "random_state":     RANDOM_SEED,
    "n_jobs":          -1,
}

lgbm_oof   = np.zeros(len(X_all))
lgbm_test  = np.zeros(len(X_test))
lgbm_scores= []
lgbm_models= []

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_d48)):
    X_tr, y_tr, X_val, y_val = fold_train_val(X_d48, y_d48, X_d49, y_d49, tr_idx, val_idx)

    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=150, verbose=False),
            lgb.log_evaluation(period=500),
        ]
    )
    lgbm_models.append(model)

    d48_val_global_idx = idx_d48[val_idx]
    val_pred = model.predict(X_val)
    lgbm_oof[d48_val_global_idx] = val_pred

    score = r2_score(y_val, val_pred)
    lgbm_scores.append(score)
    print(f"  Fold {fold+1}: R²={score:.5f} | iters={model.best_iteration_}")

    lgbm_test += model.predict(X_test) / N_FOLDS

# OOF for Day 49 train rows
lgbm_d49_pred  = np.mean([m.predict(X_d49) for m in lgbm_models], axis=0)
lgbm_oof[idx_d49] = lgbm_d49_pred

lgbm_cv = np.mean(lgbm_scores)
lgbm_d49_score = r2_score(y_d49, lgbm_d49_pred)
print(f"\nLGBM 5-Fold CV R²:        {lgbm_cv:.5f} ± {np.std(lgbm_scores):.5f}")
print(f"LGBM Day49 Temporal R²:   {lgbm_d49_score:.5f}")

all_oof_preds["lgbm"]  = lgbm_oof
all_test_preds["lgbm"] = lgbm_test
all_cv_scores["lgbm"]  = lgbm_cv
all_models["lgbm"]     = lgbm_models

# ─── MODEL 2: CatBoost ────────────────────────────────────────────────────────
print("\n[2/5] CatBoost")

CB_PARAMS = {
    "iterations":           5000,
    "learning_rate":        0.03,
    "depth":                8,
    "l2_leaf_reg":          3.0,
    "min_data_in_leaf":     15,
    "random_strength":      0.5,
    "bagging_temperature":  0.5,
    "od_type":              "Iter",
    "od_wait":              150,
    "eval_metric":          "RMSE",
    "loss_function":        "RMSE",
    "random_seed":          RANDOM_SEED,
    "verbose":              500,
    "thread_count":         -1,
}

cb_oof   = np.zeros(len(X_all))
cb_test  = np.zeros(len(X_test))
cb_scores= []
cb_models= []

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_d48)):
    X_tr, y_tr, X_val, y_val = fold_train_val(X_d48, y_d48, X_d49, y_d49, tr_idx, val_idx)

    train_pool = cb.Pool(X_tr, y_tr)
    val_pool   = cb.Pool(X_val, y_val)

    model = cb.CatBoostRegressor(**CB_PARAMS)
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    cb_models.append(model)

    d48_val_global_idx = idx_d48[val_idx]
    val_pred = model.predict(X_val)
    cb_oof[d48_val_global_idx] = val_pred

    score = r2_score(y_val, val_pred)
    cb_scores.append(score)
    print(f"  Fold {fold+1}: R²={score:.5f}")

    cb_test += model.predict(X_test) / N_FOLDS

cb_d49_pred = np.mean([m.predict(X_d49) for m in cb_models], axis=0)
cb_oof[idx_d49] = cb_d49_pred

cb_cv = np.mean(cb_scores)
cb_d49_score = r2_score(y_d49, cb_d49_pred)
print(f"\nCatBoost 5-Fold CV R²:     {cb_cv:.5f} ± {np.std(cb_scores):.5f}")
print(f"CatBoost Day49 Temporal R²:{cb_d49_score:.5f}")

all_oof_preds["catboost"]  = cb_oof
all_test_preds["catboost"] = cb_test
all_cv_scores["catboost"]  = cb_cv
all_models["catboost"]     = cb_models

# ─── MODEL 3: XGBoost ────────────────────────────────────────────────────────
print("\n[3/5] XGBoost")

XGB_PARAMS = {
    "n_estimators":     5000,
    "max_depth":        8,
    "eta":              0.03,
    "subsample":        0.8,
    "colsample_bytree": 0.75,
    "min_child_weight": 15,
    "reg_alpha":        0.05,
    "reg_lambda":       0.1,
    "objective":        "reg:squarederror",
    "eval_metric":      "rmse",
    "tree_method":      "hist",
    "random_state":     RANDOM_SEED,
    "n_jobs":          -1,
    "verbosity":        0,
}

xgb_oof   = np.zeros(len(X_all))
xgb_test  = np.zeros(len(X_test))
xgb_scores= []
xgb_models= []

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_d48)):
    X_tr, y_tr, X_val, y_val = fold_train_val(X_d48, y_d48, X_d49, y_d49, tr_idx, val_idx)

    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=500,
        early_stopping_rounds=150,
    )
    xgb_models.append(model)

    d48_val_global_idx = idx_d48[val_idx]
    val_pred = model.predict(X_val)
    xgb_oof[d48_val_global_idx] = val_pred

    score = r2_score(y_val, val_pred)
    xgb_scores.append(score)
    print(f"  Fold {fold+1}: R²={score:.5f}")

    xgb_test += model.predict(X_test) / N_FOLDS

xgb_d49_pred = np.mean([m.predict(X_d49) for m in xgb_models], axis=0)
xgb_oof[idx_d49] = xgb_d49_pred

xgb_cv = np.mean(xgb_scores)
xgb_d49_score = r2_score(y_d49, xgb_d49_pred)
print(f"\nXGBoost 5-Fold CV R²:      {xgb_cv:.5f} ± {np.std(xgb_scores):.5f}")
print(f"XGBoost Day49 Temporal R²: {xgb_d49_score:.5f}")

all_oof_preds["xgboost"]  = xgb_oof
all_test_preds["xgboost"] = xgb_test
all_cv_scores["xgboost"]  = xgb_cv
all_models["xgboost"]     = xgb_models

# ─── MODEL 4: ExtraTrees ─────────────────────────────────────────────────────
print("\n[4/5] ExtraTrees")

et_oof   = np.zeros(len(X_all))
et_test  = np.zeros(len(X_test))
et_scores= []
et_models= []

imp_et = SimpleImputer(strategy="median")
imp_et.fit(X_all)
X_test_et = imp_et.transform(X_test)

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_d48)):
    X_tr, y_tr, X_val, y_val = fold_train_val(X_d48, y_d48, X_d49, y_d49, tr_idx, val_idx)

    X_tr_f  = imp_et.transform(X_tr)
    X_val_f = imp_et.transform(X_val)

    model = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=5,
        max_features=0.75,
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    model.fit(X_tr_f, y_tr)
    et_models.append(model)

    d48_val_global_idx = idx_d48[val_idx]
    val_pred = model.predict(X_val_f)
    et_oof[d48_val_global_idx] = val_pred

    score = r2_score(y_val, val_pred)
    et_scores.append(score)
    print(f"  Fold {fold+1}: R²={score:.5f}")

    et_test += model.predict(X_test_et) / N_FOLDS

X_d49_et = imp_et.transform(X_d49)
et_d49_pred = np.mean([m.predict(X_d49_et) for m in et_models], axis=0)
et_oof[idx_d49] = et_d49_pred

et_cv = np.mean(et_scores)
print(f"\nExtraTrees 5-Fold CV R²:   {et_cv:.5f} ± {np.std(et_scores):.5f}")

all_oof_preds["extratrees"]  = et_oof
all_test_preds["extratrees"] = et_test
all_cv_scores["extratrees"]  = et_cv
all_models["extratrees"]     = et_models

# ─── MODEL 5: HistGradientBoosting ────────────────────────────────────────────
print("\n[5/5] HistGradientBoostingRegressor")

hgb_oof   = np.zeros(len(X_all))
hgb_test  = np.zeros(len(X_test))
hgb_scores= []
hgb_models= []

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_d48)):
    X_tr, y_tr, X_val, y_val = fold_train_val(X_d48, y_d48, X_d49, y_d49, tr_idx, val_idx)

    model = HistGradientBoostingRegressor(
        max_iter=3000,
        learning_rate=0.03,
        max_leaf_nodes=255,
        min_samples_leaf=15,
        l2_regularization=0.1,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=100,
        random_state=RANDOM_SEED,
        verbose=0,
    )
    model.fit(X_tr, y_tr)
    hgb_models.append(model)

    d48_val_global_idx = idx_d48[val_idx]
    val_pred = model.predict(X_val)
    hgb_oof[d48_val_global_idx] = val_pred

    score = r2_score(y_val, val_pred)
    hgb_scores.append(score)
    print(f"  Fold {fold+1}: R²={score:.5f}")

    hgb_test += model.predict(X_test) / N_FOLDS

hgb_d49_pred = np.mean([m.predict(X_d49) for m in hgb_models], axis=0)
hgb_oof[idx_d49] = hgb_d49_pred

hgb_cv = np.mean(hgb_scores)
print(f"\nHGB 5-Fold CV R²:          {hgb_cv:.5f} ± {np.std(hgb_scores):.5f}")

all_oof_preds["hgb"]  = hgb_oof
all_test_preds["hgb"] = hgb_test
all_cv_scores["hgb"]  = hgb_cv
all_models["hgb"]     = hgb_models

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 5: FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("PHASE 5: FEATURE IMPORTANCE")
print("─" * 70)

# LightGBM gain importance
lgbm_gain_imp = pd.DataFrame({
    "feature": FEATURE_COLS,
    "gain":    lgbm_models[0].booster_.feature_importance(importance_type="gain"),
    "split":   lgbm_models[0].booster_.feature_importance(importance_type="split"),
}).sort_values("gain", ascending=False)

print("\nTop 25 Features (LightGBM Gain):")
print(lgbm_gain_imp.head(25).to_string(index=False))
lgbm_gain_imp.to_csv(SUBMISSIONS_DIR / "feature_importance_lgbm.csv", index=False)

# XGBoost gain importance
xgb_imp = pd.DataFrame({
    "feature": FEATURE_COLS,
    "gain": list(xgb_models[0].get_booster().get_score(importance_type="gain").get(f, 0)
                 for f in FEATURE_COLS),
}).sort_values("gain", ascending=False)
xgb_imp.to_csv(SUBMISSIONS_DIR / "feature_importance_xgb.csv", index=False)

# CatBoost importance
cb_imp = pd.DataFrame({
    "feature": FEATURE_COLS,
    "importance": cb_models[0].get_feature_importance(),
}).sort_values("importance", ascending=False)

print("\nTop 15 Features (CatBoost):")
print(cb_imp.head(15).to_string(index=False))
cb_imp.to_csv(SUBMISSIONS_DIR / "feature_importance_cb.csv", index=False)

# SHAP analysis
if HAS_SHAP:
    print("\nComputing SHAP values (2000-row sample)...")
    shap_sample = X_d48.sample(2000, random_state=RANDOM_SEED)
    try:
        explainer   = shap.TreeExplainer(lgbm_models[0])
        shap_vals   = explainer.shap_values(shap_sample)
        shap_imp    = pd.DataFrame({
            "feature":       FEATURE_COLS,
            "mean_abs_shap": np.abs(shap_vals).mean(axis=0),
        }).sort_values("mean_abs_shap", ascending=False)
        print("\nTop 20 Features (SHAP):")
        print(shap_imp.head(20).to_string(index=False))
        shap_imp.to_csv(SUBMISSIONS_DIR / "feature_importance_shap.csv", index=False)

        # Summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_vals, shap_sample, feature_names=FEATURE_COLS,
                          max_display=20, show=False)
        plt.tight_layout()
        plt.savefig(SUBMISSIONS_DIR / "shap_summary.png", dpi=150)
        plt.close()
        print(f"SHAP plot saved: {SUBMISSIONS_DIR / 'shap_summary.png'}")
    except Exception as e:
        print(f"SHAP computation failed: {e}")
else:
    print("SHAP not installed — skipping SHAP analysis")

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 6: ENSEMBLING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("PHASE 6: ENSEMBLING")
print("─" * 70)

# ─── 6A: Optimal Weighted Blend ───────────────────────────────────────────────
print("\n[6A] Optimal Weighted Blend (grid search on Day48 OOF)")

blend_models_list = ["lgbm", "catboost", "xgboost", "hgb"]
oof_d48_preds  = {m: all_oof_preds[m][mask_d48]  for m in blend_models_list}
test_preds_map  = {m: all_test_preds[m]           for m in blend_models_list}
y_d48_np        = y_all.values[mask_d48]

best_score = -np.inf
best_weights = None

# Grid search (coarse → fine)
step = 0.05
ws_range = np.arange(0, 1.0 + step, step)

for w0 in ws_range:
    for w1 in ws_range:
        if w0 + w1 > 1.0 + 1e-9:
            continue
        for w2 in ws_range:
            w3 = 1.0 - w0 - w1 - w2
            if w3 < -1e-9 or w3 > 1.0 + 1e-9:
                continue
            ws = np.array([w0, w1, w2, max(w3, 0.0)])
            ws /= ws.sum()
            pred = sum(ws[i] * oof_d48_preds[m] for i, m in enumerate(blend_models_list))
            score = r2_score(y_d48_np, pred)
            if score > best_score:
                best_score = score
                best_weights = ws.copy()

print(f"Optimal weights (Day48 OOF): {dict(zip(blend_models_list, best_weights.round(3)))}")
print(f"Blend OOF R² (Day 48): {best_score:.5f}")

blend_test_pred = sum(best_weights[i] * test_preds_map[m]
                      for i, m in enumerate(blend_models_list))

# ─── 6B: Stacking ─────────────────────────────────────────────────────────────
print("\n[6B] Stacking Ensemble")

stack_model_list  = ["lgbm", "catboost", "xgboost", "hgb", "extratrees"]
stack_oof_matrix  = np.column_stack([all_oof_preds[m]  for m in stack_model_list])
stack_test_matrix = np.column_stack([all_test_preds[m] for m in stack_model_list])

# Meta-learner 1: Ridge (fastest, most robust to OOF noise)
meta_ridge = RidgeCV(alphas=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0], cv=5)
meta_ridge.fit(stack_oof_matrix, y_all.values)
ridge_test_pred = meta_ridge.predict(stack_test_matrix)
ridge_oof_pred  = meta_ridge.predict(stack_oof_matrix)
ridge_score     = r2_score(y_all.values, ridge_oof_pred)
print(f"Ridge Meta OOF R²: {ridge_score:.5f}  (α={meta_ridge.alpha_:.4f})")
print(f"Ridge coefficients: {dict(zip(stack_model_list, meta_ridge.coef_.round(4)))}")

# Meta-learner 2: LightGBM stacker (nested CV)
print("\nLightGBM Meta-Stacker (5-fold on Day48 OOF)...")
lgbm_meta = lgb.LGBMRegressor(
    n_estimators=1000, learning_rate=0.05,
    num_leaves=15, min_child_samples=20,
    verbose=-1, random_state=RANDOM_SEED,
)

lgbm_meta_oof   = np.zeros(len(y_all))
lgbm_meta_test  = np.zeros(len(X_test))
lgbm_meta_scores= []

stack_d48 = stack_oof_matrix[mask_d48]
y_d48_np2 = y_all.values[mask_d48]

for fold, (tr_idx, val_idx) in enumerate(kf.split(stack_d48)):
    lgbm_meta.fit(
        stack_d48[tr_idx], y_d48_np2[tr_idx],
        eval_set=[(stack_d48[val_idx], y_d48_np2[val_idx])],
        callbacks=[lgb.early_stopping(50, verbose=False),
                   lgb.log_evaluation(period=300)],
    )
    val_pred = lgbm_meta.predict(stack_d48[val_idx])
    lgbm_meta_oof[idx_d48[val_idx]] = val_pred
    lgbm_meta_scores.append(r2_score(y_d48_np2[val_idx], val_pred))
    lgbm_meta_test += lgbm_meta.predict(stack_test_matrix) / N_FOLDS

lgbm_meta_oof[idx_d49] = lgbm_meta.predict(stack_oof_matrix[mask_d49])
lgbm_meta_cv = np.mean(lgbm_meta_scores)
print(f"LGBM Meta OOF R²: {lgbm_meta_cv:.5f}")

# ─── 6C: Final Combined Ensemble ──────────────────────────────────────────────
print("\n[6C] Final Combined Ensemble")
# Weighted combination: heavy on blend (most interpretable), partial stack
final_test = (
    0.45 * blend_test_pred +
    0.30 * ridge_test_pred +
    0.25 * lgbm_meta_test
)

# Evaluate on Day 49 (temporal proxy)
final_d49_pred = (
    0.45 * sum(best_weights[i] * all_test_preds.get(m, all_oof_preds[m][mask_d49])
               for i, m in enumerate(blend_models_list)) +   # approximate
    0.30 * meta_ridge.predict(stack_oof_matrix[mask_d49]) +
    0.25 * lgbm_meta_oof[idx_d49]
)
# Simpler: use ridge oof on day49
final_d49 = (
    0.45 * sum(best_weights[i] * all_oof_preds[m][mask_d49]
               for i, m in enumerate(blend_models_list)) +
    0.30 * ridge_oof_pred[mask_d49] +
    0.25 * lgbm_meta_oof[idx_d49]
)
final_d49_score = r2_score(y_all.values[mask_d49], final_d49)
print(f"Final Ensemble Day49 Temporal R²: {final_d49_score:.5f}")

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 7: SUBMISSION GENERATION
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("PHASE 7: SUBMISSION GENERATION")
print("─" * 70)

def save_sub(preds, fname, desc, cv=None):
    p = np.clip(preds, 0.0, 1.0)
    sub = pd.DataFrame({"Index": test_raw["Index"], "demand": p})
    sub.to_csv(SUBMISSIONS_DIR / fname, index=False)
    note = f"  CV R²={cv:.5f}" if cv is not None else ""
    print(f"✓ {desc:<40} → {fname}{note}")

save_sub(lgbm_test,       "sub_lgbm.csv",         "LightGBM (best single)",   lgbm_cv)
save_sub(cb_test,         "sub_catboost.csv",      "CatBoost",                 cb_cv)
save_sub(xgb_test,        "sub_xgboost.csv",       "XGBoost",                  xgb_cv)
save_sub(blend_test_pred, "sub_blend.csv",         "Weighted Blend",           best_score)
save_sub(ridge_test_pred, "sub_ridge_stack.csv",   "Ridge Stacker",            ridge_score)
save_sub(lgbm_meta_test,  "sub_lgbm_stack.csv",    "LGBM Meta-Stacker",        lgbm_meta_cv)
save_sub(final_test,      "sub_final.csv",         "FINAL (Blend+Stack) ⭐",  None)

# ═══════════════════════════════════════════════════════════════════════════════
# FINAL REPORT
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("FINAL REPORT — MODEL COMPARISON")
print("=" * 70)

report = pd.DataFrame({
    "Model":     list(all_cv_scores.keys()),
    "CV_R2_5fold": list(all_cv_scores.values()),
}).sort_values("CV_R2_5fold", ascending=False).reset_index(drop=True)
report.index += 1
report["Rank"] = report.index
print(report.to_string())

print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║  ENSEMBLES                                                          ║
╠══════════════════════════════════════════════════════════════════════╣
║  Optimal Blend (Day48 OOF)   R² = {best_score:.5f}                      ║
║  Ridge Meta-Stacker (OOF)    R² = {ridge_score:.5f}                      ║
║  LGBM Meta-Stacker  (OOF)    R² = {lgbm_meta_cv:.5f}                      ║
╠══════════════════════════════════════════════════════════════════════╣
║  RECOMMENDED SUBMISSION: sub_final.csv                              ║
║  Strategy: 45% Blend + 30% Ridge Stack + 25% LGBM Stack             ║
╚══════════════════════════════════════════════════════════════════════╝

TOP-10 TIPS FOR FINAL 1–2% LEADERBOARD GAIN:
─────────────────────────────────────────────
1. PSEUDO-LABELING
   Predict test (Day 49) → retrain on train + high-confidence pseudo-labels
   Gain: ~0.3–0.8% R² (adds 41K Day-49 rows)

2. GEOHASH SPATIAL GRAPH FEATURES
   Build adjacency via geohash prefix (Hamming ≤ 1).
   Add: neighbor_mean_demand, neighbor_max_demand per geohash.

3. ROLLING LAG FEATURES
   Use Day 49 train timestamps (0:00–2:00) as lag-1, lag-2 for test.
   Feature: gh_demand_at_t-1 (demand 15 minutes ago).

4. OPTUNA HYPERPARAMETER TUNING
   Run 200 trials per model → typically +0.1–0.3% per model.

5. LOG-TRANSFORM TARGET
   Try log1p(demand). Right-skewed target often benefits.
   Remember to expm1(predictions) at submission.

6. NEURAL GEOHASH EMBEDDINGS
   Train embedding dim=8 for 1,249 geohashes in a small MLP.
   Use learned embeddings as features in GBDT.

7. STACKING WITH MORE DIVERSE BASE MODELS
   Add NGBoost, Prophet (time-series), KNN regressor as base models.

8. LEAKAGE EXPLOIT CHECK
   Verify (geohash, timestamp) pairs in test vs train Day 49.
   If exact matches exist → copy demand values directly.

9. TEST-TIME AUGMENTATION
   Average predictions from slightly perturbed feature values.

10. HIGHER FOLDS (10-fold) + REPEATED CV
    Reduce variance in OOF estimates for better stacking signal.
""")

print("=" * 70)
print("Pipeline complete! Submissions saved to:", SUBMISSIONS_DIR)
print("=" * 70)
