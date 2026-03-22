"""
=============================================================
Water Crisis and Irrigation Inefficiency Analysis
ML Training Pipeline  –  train.py
=============================================================
Models trained:
  Regression  : Linear Regression, Random Forest, Decision Tree
  Classification: Logistic Regression, Random Forest Classifier,
                  Decision Tree Classifier
Outputs:
  ml_model/saved_models/*.pkl
  ml_model/plots/*.png
  ml_model/model_metrics.json
=============================================================
"""

import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# ── scikit-learn ─────────────────────────────
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing   import (StandardScaler, LabelEncoder,
                                      OneHotEncoder, label_binarize)
from sklearn.pipeline        import Pipeline
from sklearn.compose         import ColumnTransformer
from sklearn.impute          import SimpleImputer

from sklearn.linear_model    import LinearRegression, LogisticRegression
from sklearn.tree            import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble        import RandomForestRegressor, RandomForestClassifier

from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    auc,
)

# Optional SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

import joblib
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
DATA   = os.path.join(BASE, "dataset", "main_water_data.csv")
MODELS = os.path.join(BASE, "ml_model", "saved_models")
PLOTS  = os.path.join(BASE, "ml_model", "plots")
os.makedirs(MODELS, exist_ok=True)
os.makedirs(PLOTS,  exist_ok=True)

# ─────────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────────
WATER_PALETTE = ["#1a6fa8", "#27a6dc", "#56c8e1", "#8edce6",
                 "#f0c929", "#f07d29", "#e03b24", "#6b1d1d"]
sns.set_theme(style="whitegrid", font_scale=1.1)


# ─────────────────────────────────────────────
# LOAD & FEATURE ENGINEERING
# ─────────────────────────────────────────────
def load_and_engineer(path=DATA):
    print("[1/7] Loading dataset …")
    df = pd.read_csv(path)
    print(f"      Shape: {df.shape}")

    # ── Derived features ─────────────────────
    # Vapor pressure deficit (already present, keep as-is)
    # Heat index
    df["heat_index"] = (df["temp_max_c"] + df["humidity_pct"] * 0.55
                        + df["solar_radiation_mj"] * 0.1)
    # Aridity index (rainfall / ET0)
    df["aridity_index"] = np.where(
        df["et0_mm_day"] > 0,
        df["rainfall_mm"] / (df["et0_mm_day"] * 30 + 1),
        0
    )
    # Net water demand
    df["net_water_demand"] = np.clip(
        df["water_requirement_mm"] * df["field_area_ha"], 0, None
    )
    # Efficiency gap
    df["efficiency_gap"] = 100 - df["irrigation_efficiency_pct"]

    # Encode target for classification
    stress_map = {"Low": 0, "Moderate": 1, "High": 2, "Extreme": 3}
    df["stress_encoded"] = df["water_stress_level"].map(stress_map)
    df["stress_encoded"] = df["stress_encoded"].fillna(1).astype(int)

    # Month cyclical encoding
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    return df


# ─────────────────────────────────────────────
# SPLIT & PREPROCESS
# ─────────────────────────────────────────────
NUM_FEATS = [
    "temp_max_c","temp_min_c","temp_mean_c","humidity_pct",
    "wind_speed_kmh","solar_radiation_mj","sunshine_hours",
    "rainfall_mm","soil_moisture_pct","vpd_kpa","et0_mm_day",
    "groundwater_level_m","field_area_ha","growth_stage",
    "irrigation_efficiency_pct","heat_index","aridity_index",
    "month_sin","month_cos",
]
CAT_FEATS = ["crop_type","soil_type","irrigation_method","season"]

def build_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_FEATS),
        ("cat", cat_pipe, CAT_FEATS),
    ])


def prepare_data(df):
    print("[2/7] Preparing train/test split …")
    FEATS  = NUM_FEATS + CAT_FEATS
    X      = df[FEATS].copy()
    y_reg  = df["water_requirement_mm"]
    y_cls  = df["stress_encoded"]

    X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te = train_test_split(
        X, y_reg, y_cls, test_size=0.2, random_state=42, stratify=y_cls
    )
    print(f"      Train {X_tr.shape[0]}  |  Test {X_te.shape[0]}")
    return X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te


# ─────────────────────────────────────────────
# TRAIN REGRESSION MODELS
# ─────────────────────────────────────────────
def train_regression(X_tr, X_te, yr_tr, yr_te):
    print("[3/7] Training regression models …")
    prep = build_preprocessor()
    prep.fit(X_tr)
    X_tr_t = prep.transform(X_tr)
    X_te_t = prep.transform(X_te)

    reg_models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree":     DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest":     RandomForestRegressor(n_estimators=150, max_depth=12,
                                                    random_state=42, n_jobs=-1),
    }

    reg_results = {}
    for name, m in reg_models.items():
        m.fit(X_tr_t, yr_tr)
        preds = m.predict(X_te_t)
        mae  = mean_absolute_error(yr_te, preds)
        rmse = np.sqrt(mean_squared_error(yr_te, preds))
        r2   = r2_score(yr_te, preds)
        cv   = cross_val_score(m, X_tr_t, yr_tr, cv=5,
                                scoring="r2", n_jobs=-1).mean()
        reg_results[name] = {
            "MAE": round(mae, 3), "RMSE": round(rmse, 3),
            "R2":  round(r2,  4), "CV_R2": round(cv, 4),
            "model": m, "preds": preds,
        }
        print(f"      {name:25s} MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}")

    # Save best (Random Forest)
    best = reg_models["Random Forest"]
    joblib.dump(best,  os.path.join(MODELS, "rf_regressor.pkl"))
    joblib.dump(prep,  os.path.join(MODELS, "preprocessor.pkl"))
    print("      [✓] Best regression model saved.")
    return reg_results, prep, X_te_t, yr_te


# ─────────────────────────────────────────────
# TRAIN CLASSIFICATION MODELS
# ─────────────────────────────────────────────
def train_classification(X_tr, X_te, yc_tr, yc_te, prep):
    print("[4/7] Training classification models …")
    X_tr_t = prep.transform(X_tr)
    X_te_t = prep.transform(X_te)

    cls_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42,
                                                    class_weight="balanced"),
        "Decision Tree":       DecisionTreeClassifier(max_depth=8, random_state=42,
                                                       class_weight="balanced"),
        "Random Forest":       RandomForestClassifier(n_estimators=150, max_depth=12,
                                                       random_state=42, n_jobs=-1,
                                                       class_weight="balanced"),
    }
    labels     = ["Low", "Moderate", "High", "Extreme"]
    cls_results= {}

    for name, m in cls_models.items():
        m.fit(X_tr_t, yc_tr)
        preds = m.predict(X_te_t)
        acc   = accuracy_score(yc_te, preds)
        prec  = precision_score(yc_te, preds, average="macro", zero_division=0)
        rec   = recall_score(yc_te, preds, average="macro", zero_division=0)
        f1    = f1_score(yc_te, preds, average="macro", zero_division=0)
        cls_results[name] = {
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1_Score": round(f1, 4),
            "model": m, "preds": preds,
        }
        print(f"      {name:25s} Acc={acc:.4f}  F1={f1:.4f}")

    # Save best classifier
    best_cls = cls_models["Random Forest"]
    joblib.dump(best_cls, os.path.join(MODELS, "rf_classifier.pkl"))
    print("      [✓] Best classification model saved.")

    # Also save label map
    label_map = {"Low":0,"Moderate":1,"High":2,"Extreme":3}
    rev_map   = {v:k for k,v in label_map.items()}
    joblib.dump(rev_map, os.path.join(MODELS, "label_map.pkl"))

    return cls_results, X_te_t, yc_te


# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
def plot_eda(df):
    print("[5/7] Generating EDA plots …")

    # ── 1. Bar: avg water req by crop ──
    fig, ax = plt.subplots(figsize=(10, 5))
    grp = df.groupby("crop_type")["water_requirement_mm"].mean().sort_values(ascending=False)
    bars = ax.bar(grp.index, grp.values, color=WATER_PALETTE[:len(grp)])
    ax.set_title("Average Water Requirement by Crop Type", fontsize=14, fontweight="bold")
    ax.set_xlabel("Crop Type"); ax.set_ylabel("Water Requirement (mm)")
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1,
                f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "bar_water_by_crop.png"), dpi=120); plt.close()

    # ── 2. Line: monthly ET0 trend ──
    fig, ax = plt.subplots(figsize=(10, 5))
    monthly = df.groupby("month")["et0_mm_day"].mean()
    ax.plot(monthly.index, monthly.values, marker="o", linewidth=2.5,
            color="#1a6fa8", markersize=8)
    ax.fill_between(monthly.index, monthly.values, alpha=0.18, color="#27a6dc")
    ax.set_title("Monthly Mean ET₀ Trend", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month"); ax.set_ylabel("ET₀ (mm/day)")
    ax.set_xticks(range(1,13))
    ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                        "Jul","Aug","Sep","Oct","Nov","Dec"])
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "line_monthly_et0.png"), dpi=120); plt.close()

    # ── 3. Pie: water stress distribution ──
    fig, ax = plt.subplots(figsize=(7, 7))
    vc = df["water_stress_level"].value_counts()
    ax.pie(vc.values, labels=vc.index, autopct="%1.1f%%",
           colors=["#27d174","#f0c929","#f07d29","#e03b24"],
           startangle=140, wedgeprops={"edgecolor":"white","linewidth":2})
    ax.set_title("Water Stress Level Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "pie_stress_distribution.png"), dpi=120); plt.close()

    # ── 4. Scatter: rainfall vs water req ──
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(df["rainfall_mm"], df["water_requirement_mm"],
                    c=df["stress_encoded"], cmap="RdYlGn_r",
                    alpha=0.5, s=18, edgecolors="none")
    plt.colorbar(sc, ax=ax, label="Stress Level (0=Low, 3=Extreme)")
    ax.set_title("Rainfall vs Water Requirement", fontsize=14, fontweight="bold")
    ax.set_xlabel("Rainfall (mm)"); ax.set_ylabel("Water Requirement (mm)")
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "scatter_rain_vs_req.png"), dpi=120); plt.close()

    # ── 5. Heatmap: feature correlations ──
    fig, ax = plt.subplots(figsize=(11, 9))
    num_cols = ["temp_mean_c","humidity_pct","rainfall_mm","et0_mm_day",
                "soil_moisture_pct","vpd_kpa","water_requirement_mm",
                "irrigation_efficiency_pct","groundwater_level_m","stress_encoded"]
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax, annot_kws={"size":8})
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "heatmap_correlation.png"), dpi=120); plt.close()

    # ── 6. Grouped bar: efficiency by method ──
    fig, ax = plt.subplots(figsize=(10, 5))
    eff = df.groupby("irrigation_method")["irrigation_efficiency_pct"].mean().sort_values(ascending=False)
    colors = ["#1a6fa8" if v >= 80 else "#f0c929" if v >= 60 else "#e03b24"
              for v in eff.values]
    ax.bar(eff.index, eff.values, color=colors)
    ax.set_ylim(0, 100)
    ax.axhline(70, color="gray", linestyle="--", alpha=0.6, label="70 % threshold")
    ax.set_title("Irrigation Efficiency by Method", fontsize=14, fontweight="bold")
    ax.set_xlabel("Irrigation Method"); ax.set_ylabel("Efficiency (%)")
    ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "bar_efficiency_method.png"), dpi=120); plt.close()

    # ── 7. Box: water req by season ──
    fig, ax = plt.subplots(figsize=(8, 5))
    df.boxplot(column="water_requirement_mm", by="season", ax=ax,
               boxprops=dict(color="#1a6fa8"), medianprops=dict(color="#e03b24", linewidth=2))
    ax.set_title("Water Requirement Distribution by Season", fontsize=13, fontweight="bold")
    ax.set_xlabel("Season"); ax.set_ylabel("Water Requirement (mm)")
    plt.suptitle("")
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "box_req_by_season.png"), dpi=120); plt.close()

    print("      [✓] 7 EDA plots saved.")


def plot_model_results(reg_results, cls_results, yr_te, yc_te):
    print("[6/7] Generating model evaluation plots …")

    # ── Regression: actual vs predicted ──
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, (name, res) in enumerate(reg_results.items()):
        ax = axes[i]
        ax.scatter(yr_te, res["preds"], alpha=0.4, s=12, color=WATER_PALETTE[i])
        lo, hi = yr_te.min(), yr_te.max()
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5)
        ax.set_title(f"{name}\nR²={res['R2']:.3f}  RMSE={res['RMSE']:.1f}", fontsize=11)
        ax.set_xlabel("Actual (mm)"); ax.set_ylabel("Predicted (mm)")
    plt.suptitle("Regression: Actual vs Predicted", fontsize=13, fontweight="bold")
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "reg_actual_vs_pred.png"), dpi=120); plt.close()

    # ── Model comparison bar ──
    metrics_df = pd.DataFrame({
        name: {"MAE": v["MAE"], "RMSE": v["RMSE"], "R2": v["R2"]}
        for name, v in reg_results.items()
    }).T
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i, col in enumerate(["MAE","RMSE","R2"]):
        metrics_df[col].plot(kind="bar", ax=axes[i],
                              color=WATER_PALETTE[:3], edgecolor="white")
        axes[i].set_title(col); axes[i].set_xticklabels(
            axes[i].get_xticklabels(), rotation=20, ha="right")
    plt.suptitle("Regression Model Comparison", fontsize=12, fontweight="bold")
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "reg_model_comparison.png"), dpi=120); plt.close()

    # ── Confusion matrix (RF classifier) ──
    labels = ["Low","Moderate","High","Extreme"]
    preds  = cls_results["Random Forest"]["preds"]
    cm     = confusion_matrix(yc_te, preds, labels=[0,1,2,3])
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("RF Classifier – Confusion Matrix", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "cls_confusion_matrix.png"), dpi=120); plt.close()

    # ── Classification comparison ──
    cls_df = pd.DataFrame({
        name: {"Accuracy": v["Accuracy"], "Precision": v["Precision"],
               "Recall": v["Recall"], "F1": v["F1_Score"]}
        for name, v in cls_results.items()
    }).T
    ax = cls_df.plot(kind="bar", figsize=(10, 5), color=WATER_PALETTE[:4], edgecolor="white")
    ax.set_title("Classification Model Comparison", fontsize=13, fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "cls_model_comparison.png"), dpi=120); plt.close()

    # ── Feature importance (RF regressor) ──
    rf_reg = reg_results["Random Forest"]["model"]
    imp = rf_reg.feature_importances_
    # We need feature names after OHE – use indices for top 15
    top_idx = np.argsort(imp)[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(15), imp[top_idx], color="#1a6fa8")
    ax.set_yticks(range(15))
    ax.set_yticklabels([f"Feature_{i}" for i in top_idx])
    ax.set_title("Top 15 Feature Importances (RF Regressor)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "feature_importance.png"), dpi=120); plt.close()

    print("      [✓] Model evaluation plots saved.")


# ─────────────────────────────────────────────
# SAVE METRICS JSON
# ─────────────────────────────────────────────
def save_metrics(reg_results, cls_results):
    clean_reg = {
        name: {k: v for k, v in res.items() if k not in ("model","preds")}
        for name, res in reg_results.items()
    }
    clean_cls = {
        name: {k: v for k, v in res.items() if k not in ("model","preds")}
        for name, res in cls_results.items()
    }
    out = {
        "timestamp": datetime.now().isoformat(),
        "regression": clean_reg,
        "classification": clean_cls,
    }
    path = os.path.join(BASE, "ml_model", "model_metrics.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"      [✓] Metrics saved → {path}")
    return out


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Water Crisis AI – ML Training Pipeline")
    print("=" * 60)

    df                               = load_and_engineer()
    X_tr,X_te,yr_tr,yr_te,yc_tr,yc_te = prepare_data(df)
    reg_results, prep, X_te_t, yr_te = train_regression(X_tr, X_te, yr_tr, yr_te)
    cls_results, _,    yc_te        = train_classification(X_tr, X_te, yc_tr, yc_te, prep)
    plot_eda(df)
    plot_model_results(reg_results, cls_results, yr_te, yc_te)
    metrics = save_metrics(reg_results, cls_results)

    print("\n[7/7] Summary")
    print("─" * 40)
    best_reg = max(reg_results.items(), key=lambda x: x[1]["R2"])
    best_cls = max(cls_results.items(), key=lambda x: x[1]["F1_Score"])
    print(f"  Best Regressor   : {best_reg[0]}  R²={best_reg[1]['R2']}")
    print(f"  Best Classifier  : {best_cls[0]}  F1={best_cls[1]['F1_Score']}")
    print("=" * 60)
    print("  Training complete! Files in ml_model/")
    print("=" * 60)
    return metrics


if __name__ == "__main__":
    main()
