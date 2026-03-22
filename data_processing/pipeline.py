"""
=============================================================
Water Crisis AI – Data Processing Module
data_processing/pipeline.py
=============================================================
Reusable ETL functions for data cleaning, encoding,
normalization, and train-test splitting.
=============================================================
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer


# ─────────────────────────────────────────────
# STEP 1: LOADING
# ─────────────────────────────────────────────
def load_dataset(path: str) -> pd.DataFrame:
    """Load and do basic type correction."""
    df = pd.read_csv(path)
    print(f"[load] Shape: {df.shape}")
    print(f"[load] Columns: {list(df.columns)}")
    return df


# ─────────────────────────────────────────────
# STEP 2: CLEANING
# ─────────────────────────────────────────────
def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Remove exact duplicates
    2. Clip numeric features to valid ranges
    3. Strip whitespace from string columns
    """
    original_len = len(df)

    # Deduplicate
    df = df.drop_duplicates()
    print(f"[clean] Dropped {original_len - len(df)} duplicate rows")

    # Strip strings
    str_cols = df.select_dtypes(include="object").columns
    for c in str_cols:
        df[c] = df[c].str.strip()

    # Clip known ranges
    clip_map = {
        "humidity_pct":             (0, 100),
        "irrigation_efficiency_pct":(0, 100),
        "growth_stage":             (1, 4),
        "month":                    (1, 12),
        "rainfall_mm":              (0, 600),
    }
    for col, (lo, hi) in clip_map.items():
        if col in df.columns:
            before = df[col].between(lo, hi).sum()
            df[col] = df[col].clip(lo, hi)

    print("[clean] Numeric clipping applied")
    return df


# ─────────────────────────────────────────────
# STEP 3: MISSING VALUE IMPUTATION
# ─────────────────────────────────────────────
def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Numeric: median imputation
    - Categorical: mode imputation
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    before = df.isnull().sum().sum()

    num_imp = SimpleImputer(strategy="median")
    cat_imp = SimpleImputer(strategy="most_frequent")

    if num_cols:
        df[num_cols] = num_imp.fit_transform(df[num_cols])
    if cat_cols:
        df[cat_cols] = cat_imp.fit_transform(df[cat_cols])

    after = df.isnull().sum().sum()
    print(f"[impute] Missing values: {before} → {after}")
    return df


# ─────────────────────────────────────────────
# STEP 4: FEATURE ENGINEERING
# ─────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived physics-informed features."""
    # Vapor pressure deficit (already present, but compute fresh)
    if "temp_mean_c" in df.columns and "humidity_pct" in df.columns:
        df["vpd_computed"] = (
            0.6108 * np.exp(17.27 * df["temp_mean_c"] / (df["temp_mean_c"] + 237.3))
            * (1 - df["humidity_pct"] / 100)
        ).clip(0)

    # Heat index
    if "temp_max_c" in df.columns:
        df["heat_index"] = (
            df["temp_max_c"]
            + df.get("humidity_pct", 65) * 0.55
            + df.get("solar_radiation_mj", 18) * 0.1
        )

    # Aridity index
    if "rainfall_mm" in df.columns and "et0_mm_day" in df.columns:
        df["aridity_index"] = df["rainfall_mm"] / (df["et0_mm_day"] * 30 + 1)

    # Cyclical month encoding
    if "month" in df.columns:
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Efficiency gap
    if "irrigation_efficiency_pct" in df.columns:
        df["efficiency_gap"] = 100 - df["irrigation_efficiency_pct"]

    print(f"[engineer] Added derived features → {len(df.columns)} total columns")
    return df


# ─────────────────────────────────────────────
# STEP 5: ENCODING
# ─────────────────────────────────────────────
def encode_categoricals(df: pd.DataFrame,
                         ordinal_cols: list = None,
                         onehot_cols: list = None) -> pd.DataFrame:
    """
    ordinal_cols  → LabelEncoder (ordered categories)
    onehot_cols   → pd.get_dummies (nominal categories)
    """
    if ordinal_cols is None:
        ordinal_cols = []
    if onehot_cols is None:
        onehot_cols = ["crop_type","soil_type","irrigation_method","season"]

    # Ordinal encoding
    le = LabelEncoder()
    for col in ordinal_cols:
        if col in df.columns:
            df[col + "_enc"] = le.fit_transform(df[col].astype(str))

    # One-hot encoding
    existing_ohe = [c for c in onehot_cols if c in df.columns]
    if existing_ohe:
        df = pd.get_dummies(df, columns=existing_ohe, drop_first=False)
        print(f"[encode] One-hot encoded: {existing_ohe}")

    # Encode target label
    if "water_stress_level" in df.columns:
        stress_map = {"Low": 0, "Moderate": 1, "High": 2, "Extreme": 3}
        df["stress_encoded"] = df["water_stress_level"].map(stress_map).fillna(1).astype(int)

    return df


# ─────────────────────────────────────────────
# STEP 6: SCALING
# ─────────────────────────────────────────────
def scale_features(X_train: pd.DataFrame,
                   X_test: pd.DataFrame,
                   method: str = "standard") -> tuple:
    """
    Fit scaler on training set only; transform both sets.
    method: 'standard' (z-score) | 'minmax' (0-1)
    """
    scaler = StandardScaler() if method == "standard" else MinMaxScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns, index=X_test.index
    )
    print(f"[scale] Applied {method} scaling to {len(X_train.columns)} features")
    return X_train_scaled, X_test_scaled, scaler


# ─────────────────────────────────────────────
# STEP 7: TRAIN–TEST SPLIT
# ─────────────────────────────────────────────
def split_dataset(X: pd.DataFrame,
                  y_reg: pd.Series,
                  y_cls: pd.Series,
                  test_size: float = 0.20,
                  val_size: float = 0.10,
                  random_state: int = 42) -> dict:
    """
    Stratified 70/10/20 split:
      train_reg, val_reg, test_reg
      train_cls, val_cls, test_cls
    """
    # First split off test set
    X_tv, X_te, yr_tv, yr_te, yc_tv, yc_te = train_test_split(
        X, y_reg, y_cls,
        test_size=test_size,
        random_state=random_state,
        stratify=y_cls,
    )
    # Split remaining into train + validation
    val_frac = val_size / (1 - test_size)
    X_tr, X_val, yr_tr, yr_val, yc_tr, yc_val = train_test_split(
        X_tv, yr_tv, yc_tv,
        test_size=val_frac,
        random_state=random_state,
        stratify=yc_tv,
    )

    print(f"[split] Train: {len(X_tr)}  Val: {len(X_val)}  Test: {len(X_te)}")
    return {
        "X_train": X_tr, "X_val": X_val, "X_test": X_te,
        "y_reg_train": yr_tr, "y_reg_val": yr_val, "y_reg_test": yr_te,
        "y_cls_train": yc_tr, "y_cls_val": yc_val, "y_cls_test": yc_te,
    }


# ─────────────────────────────────────────────
# STEP 8: FULL PIPELINE
# ─────────────────────────────────────────────
def run_full_pipeline(data_path: str,
                      target_reg: str = "water_requirement_mm",
                      target_cls: str = "stress_encoded") -> dict:
    """
    Execute all preprocessing steps and return ready-to-train splits.
    """
    print("=" * 50)
    print("  Data Processing Pipeline")
    print("=" * 50)

    df = load_dataset(data_path)
    df = clean_dataset(df)
    df = impute_missing(df)
    df = engineer_features(df)
    df = encode_categoricals(df)

    # Select numeric features only (after encoding)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    drop_cols = [target_reg, target_cls, "record_id", "year",
                 "stress_encoded", "month"] + \
                [c for c in num_cols if "water_stress" in c.lower()]
    feat_cols = [c for c in num_cols if c not in drop_cols and c in df.columns]

    X      = df[feat_cols].fillna(0)
    y_reg  = df[target_reg] if target_reg in df.columns else pd.Series([0]*len(df))
    y_cls  = df[target_cls] if target_cls in df.columns else pd.Series([1]*len(df))

    splits = split_dataset(X, y_reg, y_cls)

    # Scale
    splits["X_train"], splits["X_test"], splits["scaler"] = scale_features(
        splits["X_train"], splits["X_test"]
    )

    print("=" * 50)
    print("  Pipeline complete!")
    print("=" * 50)
    return splits, feat_cols


# ─────────────────────────────────────────────
# DATA QUALITY REPORT
# ─────────────────────────────────────────────
def data_quality_report(df: pd.DataFrame) -> dict:
    """Return a structured data quality summary dict."""
    report = {
        "total_rows":    int(len(df)),
        "total_cols":    int(len(df.columns)),
        "missing_cells": int(df.isnull().sum().sum()),
        "missing_pct":   round(df.isnull().mean().mean() * 100, 2),
        "duplicate_rows":int(df.duplicated().sum()),
        "numeric_cols":  int(len(df.select_dtypes(include=[np.number]).columns)),
        "categorical_cols": int(len(df.select_dtypes(include="object").columns)),
        "column_missing": df.isnull().sum()[df.isnull().sum() > 0].to_dict(),
    }
    if "water_stress_level" in df.columns:
        report["class_distribution"] = df["water_stress_level"].value_counts().to_dict()
    return report


if __name__ == "__main__":
    import os
    DATA = os.path.join(os.path.dirname(__file__), "..", "dataset", "main_water_data.csv")
    splits, features = run_full_pipeline(DATA)
    print(f"\nFeatures used ({len(features)}):\n{features[:10]} ...")
