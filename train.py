"""
train.py
--------
Trains and evaluates two model families (RandomForest, XGBoost) to
predict:
  - total_cost                                  (single regressor)
  - [transport, accommodation, food, activities] (multi-output regressor)

Preprocessing:
  - destination            -> target-encoded (mean total_cost per
                               destination, computed on TRAIN fold only
                               to avoid leakage), because destination has
                               37 categories and one-hot would be sparse
                               and less informative for tree models.
  - transport_mode,
    accommodation_type,
    season                 -> one-hot encoded (low cardinality, and we
                               want the trees to split cleanly on them)
  - duration_days,
    group_size              -> passed through as-is (numeric)

The best model (by test R² on total_cost) is saved to /models along
with the fitted preprocessing objects, so app.py can load everything
and run inference without needing this script.

Run:
    python train.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from preprocessing import TargetEncoder

DATA_PATH = "data/trip_costs.csv"
MODELS_DIR = "models"
RANDOM_STATE = 42

CATEGORY_TARGETS = ["transport_cost", "accommodation_cost", "food_cost", "activities_cost"]
TOTAL_TARGET = "total_cost"

NUMERIC_FEATURES = ["duration_days", "group_size"]
ONEHOT_FEATURES = ["transport_mode", "accommodation_type", "season"]
TARGET_ENCODE_FEATURE = "destination"


def build_feature_matrix(df: pd.DataFrame, target_encoder: TargetEncoder, onehot_encoder: OneHotEncoder, fit: bool):
    """Builds the final numeric feature matrix X from raw columns."""
    numeric = df[NUMERIC_FEATURES].to_numpy(dtype=float)

    if fit:
        dest_encoded = target_encoder.fit_transform(df[TARGET_ENCODE_FEATURE], df[TOTAL_TARGET])
        onehot_encoded = onehot_encoder.fit_transform(df[ONEHOT_FEATURES])
    else:
        dest_encoded = target_encoder.transform(df[TARGET_ENCODE_FEATURE])
        onehot_encoded = onehot_encoder.transform(df[ONEHOT_FEATURES])

    X = np.hstack([numeric, dest_encoded, onehot_encoded])
    return X


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print(f"Loading data from {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH)

    # 80/20 split done ONCE, shared across total + category models so
    # everything is evaluated on the exact same held-out rows.
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)

    # ---- Preprocessing (fit on train only) ----
    target_encoder = TargetEncoder()
    onehot_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    X_train = build_feature_matrix(train_df, target_encoder, onehot_encoder, fit=True)
    X_test = build_feature_matrix(test_df, target_encoder, onehot_encoder, fit=False)

    feature_names = (
        NUMERIC_FEATURES
        + ["destination_target_enc"]
        + list(onehot_encoder.get_feature_names_out(ONEHOT_FEATURES))
    )
    print(f"Feature matrix: {X_train.shape[1]} features -> {feature_names}")

    y_train_total = train_df[TOTAL_TARGET].to_numpy()
    y_test_total = test_df[TOTAL_TARGET].to_numpy()
    y_train_cat = train_df[CATEGORY_TARGETS].to_numpy()
    y_test_cat = test_df[CATEGORY_TARGETS].to_numpy()

    # ---- Model zoo ----
    rf_total = RandomForestRegressor(
        n_estimators=300, max_depth=None, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
    )
    xgb_total = XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    rf_cat = MultiOutputRegressor(
        RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE)
    )
    xgb_cat = MultiOutputRegressor(
        XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    )

    results = {}

    print("\nTraining RandomForest (total_cost) ...")
    rf_total.fit(X_train, y_train_total)
    results[("RandomForest", "total_cost")] = evaluate(y_test_total, rf_total.predict(X_test))

    print("Training XGBoost (total_cost) ...")
    xgb_total.fit(X_train, y_train_total)
    results[("XGBoost", "total_cost")] = evaluate(y_test_total, xgb_total.predict(X_test))

    print("Training RandomForest (category breakdown, multi-output) ...")
    rf_cat.fit(X_train, y_train_cat)
    rf_cat_pred = rf_cat.predict(X_test)

    print("Training XGBoost (category breakdown, multi-output) ...")
    xgb_cat.fit(X_train, y_train_cat)
    xgb_cat_pred = xgb_cat.predict(X_test)

    for i, cat in enumerate(CATEGORY_TARGETS):
        results[("RandomForest", cat)] = evaluate(y_test_cat[:, i], rf_cat_pred[:, i])
        results[("XGBoost", cat)] = evaluate(y_test_cat[:, i], xgb_cat_pred[:, i])

    # ---- Comparison table ----
    rows = []
    for (model_name, target_name), metrics in results.items():
        rows.append(
            {
                "model": model_name,
                "target": target_name,
                "MAE": round(metrics["MAE"], 2),
                "RMSE": round(metrics["RMSE"], 2),
                "R2": round(metrics["R2"], 4),
            }
        )
    comparison_df = pd.DataFrame(rows).sort_values(["target", "model"]).reset_index(drop=True)

    print("\n=== Model comparison (held-out 20% test set) ===")
    print(comparison_df.to_string(index=False))

    # ---- Pick the best model per prediction task by R2 on total_cost ----
    total_r2_rf = results[("RandomForest", "total_cost")]["R2"]
    total_r2_xgb = results[("XGBoost", "total_cost")]["R2"]
    best_total_name = "xgboost" if total_r2_xgb >= total_r2_rf else "random_forest"
    best_total_model = xgb_total if best_total_name == "xgboost" else rf_total

    cat_r2_rf = np.mean([results[("RandomForest", c)]["R2"] for c in CATEGORY_TARGETS])
    cat_r2_xgb = np.mean([results[("XGBoost", c)]["R2"] for c in CATEGORY_TARGETS])
    best_cat_name = "xgboost" if cat_r2_xgb >= cat_r2_rf else "random_forest"
    best_cat_model = xgb_cat if best_cat_name == "xgboost" else rf_cat

    print(f"\nBest total_cost model: {best_total_name} (R2={max(total_r2_rf, total_r2_xgb):.4f})")
    print(f"Best category model:   {best_cat_name} (avg R2={max(cat_r2_rf, cat_r2_xgb):.4f})")

    # ---- Persist everything needed for inference ----
    joblib.dump(best_total_model, os.path.join(MODELS_DIR, "total_cost_model.joblib"))
    joblib.dump(best_cat_model, os.path.join(MODELS_DIR, "category_cost_model.joblib"))
    joblib.dump(target_encoder, os.path.join(MODELS_DIR, "target_encoder.joblib"))
    joblib.dump(onehot_encoder, os.path.join(MODELS_DIR, "onehot_encoder.joblib"))

    meta = {
        "numeric_features": NUMERIC_FEATURES,
        "onehot_features": ONEHOT_FEATURES,
        "target_encode_feature": TARGET_ENCODE_FEATURE,
        "category_targets": CATEGORY_TARGETS,
        "total_target": TOTAL_TARGET,
        "best_total_model": best_total_name,
        "best_category_model": best_cat_name,
        "feature_names": feature_names,
        "known_destinations": sorted(target_encoder.mapping_.keys()),
        "known_transport_modes": sorted(df["transport_mode"].unique().tolist()),
        "known_accommodation_types": sorted(df["accommodation_type"].unique().tolist()),
        "known_seasons": sorted(df["season"].unique().tolist()),
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    comparison_df.to_csv(os.path.join(MODELS_DIR, "model_comparison.csv"), index=False)

    print(f"\nSaved models + encoders + metadata to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
