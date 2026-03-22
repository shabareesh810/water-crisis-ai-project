"""
=============================================================
Water Crisis AI – MLflow Experiment Tracking
mlops/mlflow_tracking.py
=============================================================
Wraps the training pipeline with full MLflow logging.
Run: python mlops/mlflow_tracking.py
Tracking UI: mlflow ui  (open http://localhost:5000)
=============================================================
"""

import os, sys, json
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW = True
except ImportError:
    MLFLOW = False
    print("[!] mlflow not installed. Install with: pip install mlflow")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, precision_score, recall_score,
)
import joblib

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA    = os.path.join(BASE, "dataset", "main_water_data.csv")
MODELS  = os.path.join(BASE, "ml_model", "saved_models")
os.makedirs(MODELS, exist_ok=True)

NUM_FEATS = [
    "temp_max_c","temp_min_c","temp_mean_c","humidity_pct","wind_speed_kmh",
    "solar_radiation_mj","sunshine_hours","rainfall_mm","soil_moisture_pct",
    "vpd_kpa","et0_mm_day","groundwater_level_m","field_area_ha","growth_stage",
    "irrigation_efficiency_pct","heat_index","aridity_index","month_sin","month_cos",
]
CAT_FEATS = ["crop_type","soil_type","irrigation_method","season"]


def load_and_engineer():
    df = pd.read_csv(DATA)
    df["heat_index"]    = df["temp_max_c"] + df["humidity_pct"]*0.55 + df["solar_radiation_mj"]*0.1
    df["aridity_index"] = df["rainfall_mm"] / (df["et0_mm_day"]*30 + 1)
    df["month_sin"]     = np.sin(2*np.pi*df["month"]/12)
    df["month_cos"]     = np.cos(2*np.pi*df["month"]/12)
    df["stress_encoded"]= df["water_stress_level"].map(
        {"Low":0,"Moderate":1,"High":2,"Extreme":3}).fillna(1).astype(int)
    return df


def build_preprocessor():
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num_pipe, NUM_FEATS), ("cat", cat_pipe, CAT_FEATS)])


def run_experiment():
    if MLFLOW:
        mlflow.set_tracking_uri("http://localhost:5000")
        mlflow.set_experiment("water_crisis_irrigation_analysis")

    df = load_and_engineer()
    X  = df[NUM_FEATS + CAT_FEATS]
    y_reg = df["water_requirement_mm"]
    y_cls = df["stress_encoded"]

    X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te = train_test_split(
        X, y_reg, y_cls, test_size=0.2, random_state=42, stratify=y_cls)

    prep = build_preprocessor()
    prep.fit(X_tr)
    X_tr_t = prep.transform(X_tr)
    X_te_t  = prep.transform(X_te)

    # ── Regression experiments ─────────────────────────
    reg_configs = [
        ("linear_regression",  LinearRegression(),                               {}),
        ("decision_tree_reg",  DecisionTreeRegressor(max_depth=8, random_state=42), {"max_depth":8}),
        ("random_forest_reg",  RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1),
                               {"n_estimators":150,"max_depth":12}),
    ]

    for name, model, params in reg_configs:
        if MLFLOW:
            with mlflow.start_run(run_name=name):
                _log_reg_run(mlflow, name, model, params, X_tr_t, X_te_t, yr_tr, yr_te, prep)
        else:
            _log_reg_run(None, name, model, params, X_tr_t, X_te_t, yr_tr, yr_te, prep)

    # ── Classification experiments ─────────────────────
    cls_configs = [
        ("logistic_regression", LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"), {}),
        ("decision_tree_cls",   DecisionTreeClassifier(max_depth=8, random_state=42, class_weight="balanced"), {"max_depth":8}),
        ("random_forest_cls",   RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1, class_weight="balanced"),
                                {"n_estimators":150,"max_depth":12}),
    ]

    for name, model, params in cls_configs:
        if MLFLOW:
            with mlflow.start_run(run_name=name):
                _log_cls_run(mlflow, name, model, params, X_tr_t, X_te_t, yc_tr, yc_te, prep)
        else:
            _log_cls_run(None, name, model, params, X_tr_t, X_te_t, yc_tr, yc_te, prep)

    print("\n[✓] MLflow experiments logged.")
    if MLFLOW:
        print("     Open http://localhost:5000 to view experiment tracking UI")


def _log_reg_run(mlflow, name, model, params, X_tr_t, X_te_t, yr_tr, yr_te, prep):
    model.fit(X_tr_t, yr_tr)
    preds = model.predict(X_te_t)
    mae  = float(mean_absolute_error(yr_te, preds))
    rmse = float(np.sqrt(mean_squared_error(yr_te, preds)))
    r2   = float(r2_score(yr_te, preds))
    cv   = float(cross_val_score(model, X_tr_t, yr_tr, cv=5, scoring="r2", n_jobs=-1).mean())

    print(f"  [{name}] MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}  CV_R²={cv:.4f}")

    if mlflow:
        mlflow.log_params({**params, "model_type":"regression"})
        mlflow.log_metrics({"MAE":mae,"RMSE":rmse,"R2":r2,"CV_R2":cv})
        mlflow.sklearn.log_model(model, name, registered_model_name=f"WaterCrisis_{name}")

    if "random_forest" in name:
        joblib.dump(model, os.path.join(MODELS, "rf_regressor.pkl"))
        joblib.dump(prep,  os.path.join(MODELS, "preprocessor.pkl"))
        label_map = {0:"Low",1:"Moderate",2:"High",3:"Extreme"}
        joblib.dump(label_map, os.path.join(MODELS, "label_map.pkl"))


def _log_cls_run(mlflow, name, model, params, X_tr_t, X_te_t, yc_tr, yc_te, prep):
    model.fit(X_tr_t, yc_tr)
    preds = model.predict(X_te_t)
    acc  = float(accuracy_score(yc_te, preds))
    prec = float(precision_score(yc_te, preds, average="macro", zero_division=0))
    rec  = float(recall_score(yc_te, preds, average="macro", zero_division=0))
    f1   = float(f1_score(yc_te, preds, average="macro", zero_division=0))

    print(f"  [{name}] Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}")

    if mlflow:
        mlflow.log_params({**params, "model_type":"classification"})
        mlflow.log_metrics({"Accuracy":acc,"Precision":prec,"Recall":rec,"F1_Score":f1})
        mlflow.sklearn.log_model(model, name, registered_model_name=f"WaterCrisis_{name}")

    if "random_forest" in name:
        joblib.dump(model, os.path.join(MODELS, "rf_classifier.pkl"))


if __name__ == "__main__":
    print("=" * 55)
    print("  Water Crisis AI – MLflow Experiment Tracking")
    print("=" * 55)
    run_experiment()
