"""
=============================================================
Water Crisis and Irrigation Inefficiency Analysis
FastAPI Backend  –  app.py
=============================================================
Endpoints:
  POST  /predict          ← single prediction
  POST  /predict/batch    ← batch predictions
  POST  /upload           ← upload CSV for analysis
  GET   /analyze          ← dataset statistics
  GET   /dashboard        ← dashboard data (charts)
  GET   /report           ← generate summary report
  GET   /health           ← health check
  GET   /models           ← model info
=============================================================
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field, validator
import joblib, json, os, io
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional, List
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
BASE    = os.path.dirname(os.path.abspath(__file__))
MODELS  = os.path.join(BASE, "ml_model", "saved_models")
METRICS = os.path.join(BASE, "ml_model", "model_metrics.json")

app = FastAPI(
    title       = "Water Crisis AI API",
    description = "Irrigation Inefficiency Analysis using Machine Learning",
    version     = "1.0.0",
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

# CORS – allow all origins for academic demo
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"], allow_credentials=True,
)

# ─────────────────────────────────────────────
# LOAD MODELS AT STARTUP
# ─────────────────────────────────────────────
_models = {}

def load_models():
    try:
        _models["regressor"]    = joblib.load(os.path.join(MODELS, "rf_regressor.pkl"))
        _models["classifier"]   = joblib.load(os.path.join(MODELS, "rf_classifier.pkl"))
        _models["preprocessor"] = joblib.load(os.path.join(MODELS, "preprocessor.pkl"))
        _models["label_map"]    = joblib.load(os.path.join(MODELS, "label_map.pkl"))
        print("[✓] Models loaded successfully")
    except Exception as e:
        print(f"[!] Could not load models: {e}")

load_models()

# ─────────────────────────────────────────────
# PYDANTIC SCHEMAS
# ─────────────────────────────────────────────
class WaterInput(BaseModel):
    temp_max_c:               float = Field(35.0, ge=-5,  le=55)
    temp_min_c:               float = Field(22.0, ge=-5,  le=45)
    temp_mean_c:              float = Field(28.5, ge=-5,  le=50)
    humidity_pct:             float = Field(65.0, ge=0,   le=100)
    wind_speed_kmh:           float = Field(12.0, ge=0,   le=100)
    solar_radiation_mj:       float = Field(18.0, ge=0,   le=35)
    sunshine_hours:           float = Field(8.0,  ge=0,   le=16)
    rainfall_mm:              float = Field(5.0,  ge=0,   le=500)
    soil_moisture_pct:        float = Field(28.0, ge=0,   le=60)
    vpd_kpa:                  float = Field(1.2,  ge=0,   le=10)
    et0_mm_day:               float = Field(5.5,  ge=0,   le=20)
    groundwater_level_m:      float = Field(15.0, ge=0,   le=100)
    field_area_ha:            float = Field(5.0,  ge=0.1, le=500)
    growth_stage:             int   = Field(2,    ge=1,   le=4)
    irrigation_efficiency_pct:float = Field(65.0, ge=0,   le=100)
    month:                    int   = Field(6,    ge=1,   le=12)
    crop_type:                str   = Field("Rice")
    soil_type:                str   = Field("Alluvial")
    irrigation_method:        str   = Field("Flood")
    season:                   str   = Field("Kharif")


class BatchInput(BaseModel):
    records: List[WaterInput]


# ─────────────────────────────────────────────
# HELPERS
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

def engineer(d: dict) -> pd.DataFrame:
    df = pd.DataFrame([d])
    df["heat_index"]    = (df["temp_max_c"] + df["humidity_pct"] * 0.55
                           + df["solar_radiation_mj"] * 0.1)
    df["aridity_index"] = df["rainfall_mm"] / (df["et0_mm_day"] * 30 + 1)
    df["month_sin"]     = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"]     = np.cos(2 * np.pi * df["month"] / 12)
    return df[NUM_FEATS + CAT_FEATS]

def risk_indicator(stress: str) -> dict:
    MAP = {
        "Low":      {"color": "green",  "hex": "#27d174", "icon": "✅", "alert": False},
        "Moderate": {"color": "yellow", "hex": "#f0c929", "icon": "⚠️",  "alert": False},
        "High":     {"color": "orange", "hex": "#f07d29", "icon": "🟠", "alert": True},
        "Extreme":  {"color": "red",    "hex": "#e03b24", "icon": "🔴", "alert": True},
    }
    return MAP.get(stress, MAP["Moderate"])

def irrigation_advice(water_req: float, stress: str, method: str) -> str:
    tips = {
        "Flood":    "⚡ Consider switching to Drip or Sprinkler to save 30-50% water.",
        "Sprinkler":"💧 Maintain sprinkler heads. Consider deficit irrigation.",
        "Drip":     "✅ Drip irrigation is optimal. Maintain emitters regularly.",
        "Furrow":   "⚠️ Furrow irrigation loses 35%. Consider converting to drip.",
        "Sub-Surface Drip": "✅ Excellent method. Monitor soil moisture sensors.",
    }
    if water_req > 200:
        action = f"🚨 CRITICAL: Apply {water_req:.0f} mm irrigation immediately."
    elif water_req > 100:
        action = f"⚠️  Apply {water_req:.0f} mm irrigation within 2 days."
    elif water_req > 50:
        action = f"💧 Schedule {water_req:.0f} mm irrigation this week."
    else:
        action = f"✅ Low demand. Apply {water_req:.0f} mm as scheduled."
    return f"{action} {tips.get(method,'')}"


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": list(_models.keys()),
        "version": "1.0.0",
    }


@app.get("/models", tags=["System"])
def models_info():
    metrics = {}
    if os.path.exists(METRICS):
        with open(METRICS) as f:
            metrics = json.load(f)
    return {
        "models": [
            {"name": "RF Regressor",   "task": "regression",     "file": "rf_regressor.pkl"},
            {"name": "RF Classifier",  "task": "classification", "file": "rf_classifier.pkl"},
        ],
        "metrics": metrics,
    }


@app.post("/predict", tags=["Prediction"])
def predict(inp: WaterInput):
    if not _models:
        raise HTTPException(503, "Models not loaded. Run train.py first.")

    X = engineer(inp.dict())
    X_t   = _models["preprocessor"].transform(X)

    water_req = float(_models["regressor"].predict(X_t)[0])
    water_req = round(max(0, water_req), 2)

    stress_code = int(_models["classifier"].predict(X_t)[0])
    stress_label= _models["label_map"].get(stress_code, "Moderate")

    proba_raw = _models["classifier"].predict_proba(X_t)[0]
    stress_proba = {
        _models["label_map"].get(i, str(i)): round(float(p), 4)
        for i, p in enumerate(proba_raw)
    }

    risk   = risk_indicator(stress_label)
    advice = irrigation_advice(water_req, stress_label, inp.irrigation_method)

    return {
        "prediction": {
            "water_requirement_mm":     water_req,
            "water_stress_level":       stress_label,
            "stress_probability":       stress_proba,
        },
        "risk_indicator": risk,
        "recommendation": advice,
        "input_summary": {
            "crop": inp.crop_type, "season": inp.season,
            "method": inp.irrigation_method,
            "area_ha": inp.field_area_ha,
        },
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/predict/batch", tags=["Prediction"])
def predict_batch(inp: BatchInput):
    results = []
    for rec in inp.records:
        results.append(predict(rec))
    return {"count": len(results), "results": results}


@app.post("/upload", tags=["Data"])
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only CSV files accepted.")
    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))

    # Quick profile
    profile = {
        "filename": file.filename,
        "rows":     int(len(df)),
        "columns":  int(len(df.columns)),
        "column_names": list(df.columns),
        "missing_values": int(df.isnull().sum().sum()),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }
    if "water_stress_level" in df.columns:
        profile["stress_distribution"] = df["water_stress_level"].value_counts().to_dict()
    if "water_requirement_mm" in df.columns:
        profile["water_req_stats"] = {
            "mean":   round(float(df["water_requirement_mm"].mean()), 2),
            "max":    round(float(df["water_requirement_mm"].max()), 2),
            "min":    round(float(df["water_requirement_mm"].min()), 2),
            "std":    round(float(df["water_requirement_mm"].std()), 2),
        }
    return profile


@app.get("/analyze", tags=["Analytics"])
def analyze(
    state: Optional[str] = Query(None),
    season: Optional[str] = Query(None),
    crop: Optional[str] = Query(None),
):
    data_path = os.path.join(BASE, "dataset", "main_water_data.csv")
    if not os.path.exists(data_path):
        raise HTTPException(404, "Dataset not found. Run generate_dataset.py first.")
    df = pd.read_csv(data_path)

    if state:  df = df[df["state"] == state]
    if season: df = df[df["season"] == season]
    if crop:   df = df[df["crop_type"] == crop]

    if len(df) == 0:
        raise HTTPException(404, "No records match the given filters.")

    return {
        "filters": {"state": state, "season": season, "crop": crop},
        "record_count": int(len(df)),
        "water_requirement_mm": {
            "mean":   round(float(df["water_requirement_mm"].mean()), 2),
            "median": round(float(df["water_requirement_mm"].median()), 2),
            "max":    round(float(df["water_requirement_mm"].max()), 2),
            "min":    round(float(df["water_requirement_mm"].min()), 2),
        },
        "stress_distribution": df["water_stress_level"].value_counts().to_dict(),
        "top_crops_by_water_demand": (
            df.groupby("crop_type")["water_requirement_mm"]
            .mean().sort_values(ascending=False)
            .round(2).head(5).to_dict()
        ),
        "efficiency_by_method": (
            df.groupby("irrigation_method")["irrigation_efficiency_pct"]
            .mean().round(2).to_dict()
        ),
        "avg_et0_mm_day":      round(float(df["et0_mm_day"].mean()), 3),
        "avg_groundwater_m":   round(float(df["groundwater_level_m"].mean()), 2),
        "avg_rainfall_mm":     round(float(df["rainfall_mm"].mean()), 2),
    }


@app.get("/dashboard", tags=["Dashboard"])
def dashboard_data():
    """Returns all chart data for the frontend dashboard."""
    data_path = os.path.join(BASE, "dataset", "main_water_data.csv")
    rain_path = os.path.join(BASE, "dataset", "rainfall_data.csv")
    crop_path = os.path.join(BASE, "dataset", "crop_data.csv")
    irr_path  = os.path.join(BASE, "dataset", "irrigation_data.csv")

    df     = pd.read_csv(data_path)
    rain   = pd.read_csv(rain_path)
    crop   = pd.read_csv(crop_path)
    irr    = pd.read_csv(irr_path)

    # 1. Monthly water requirement trend
    monthly_req = (df.groupby("month")["water_requirement_mm"]
                   .mean().round(2).to_dict())

    # 2. Crop water demand
    crop_demand = (df.groupby("crop_type")["water_requirement_mm"]
                   .mean().sort_values(ascending=False).round(2).to_dict())

    # 3. Stress distribution
    stress_dist = df["water_stress_level"].value_counts().to_dict()

    # 4. Efficiency by irrigation method
    eff_method = (df.groupby("irrigation_method")["irrigation_efficiency_pct"]
                  .mean().round(2).to_dict())

    # 5. State-wise water requirement
    state_req = (df.groupby("state")["water_requirement_mm"]
                 .mean().sort_values(ascending=False).round(2).head(10).to_dict())

    # 6. Monthly rainfall trend (from rainfall dataset)
    monthly_rain = (rain.groupby("month")["actual_rainfall_mm"]
                    .mean().round(2).to_dict())

    # 7. Soil type vs water req
    soil_req = (df.groupby("soil_type")["water_requirement_mm"]
                .mean().round(2).to_dict())

    # 8. Groundwater depletion trend
    gw_trend = (df.groupby("year")["groundwater_level_m"]
                .mean().round(2).to_dict())

    # 9. Season-wise crop yield
    crop_yield = (crop.groupby("season")["yield_t_per_ha"]
                  .mean().round(2).to_dict())

    # 10. Irrigation method distribution
    irr_dist = irr["irrigation_method"].value_counts().to_dict()

    # KPI cards
    kpis = {
        "total_records":       int(len(df)),
        "avg_water_req_mm":    round(float(df["water_requirement_mm"].mean()), 1),
        "avg_irr_efficiency":  round(float(df["irrigation_efficiency_pct"].mean()), 1),
        "pct_high_extreme_stress": round(
            float(len(df[df["water_stress_level"].isin(["High","Extreme"])]) / len(df) * 100), 1
        ),
        "avg_et0":             round(float(df["et0_mm_day"].mean()), 2),
        "avg_groundwater_m":   round(float(df["groundwater_level_m"].mean()), 1),
    }

    return {
        "kpis":           kpis,
        "monthly_water_req":    monthly_req,
        "crop_demand":          crop_demand,
        "stress_distribution":  stress_dist,
        "efficiency_by_method": eff_method,
        "state_water_req":      state_req,
        "monthly_rainfall":     monthly_rain,
        "soil_vs_water_req":    soil_req,
        "groundwater_trend":    gw_trend,
        "crop_yield_by_season": crop_yield,
        "irrigation_method_dist": irr_dist,
    }


@app.get("/report", tags=["Reports"])
def generate_report(format: str = Query("json")):
    """Returns a structured summary report."""
    data_path = os.path.join(BASE, "dataset", "main_water_data.csv")
    df = pd.read_csv(data_path)
    metrics = {}
    if os.path.exists(METRICS):
        with open(METRICS) as f:
            metrics = json.load(f)

    report = {
        "report_title":  "Water Crisis & Irrigation Inefficiency Analysis",
        "generated_at":  datetime.now().isoformat(),
        "period":        f"{int(df['year'].min())} – {int(df['year'].max())}",
        "coverage":      f"{df['state'].nunique()} states, {df['district'].nunique()} districts",
        "executive_summary": {
            "total_records_analyzed": int(len(df)),
            "avg_water_req_mm":       round(float(df["water_requirement_mm"].mean()), 1),
            "max_water_req_mm":       round(float(df["water_requirement_mm"].max()), 1),
            "pct_extreme_stress":     round(
                float((df["water_stress_level"] == "Extreme").mean() * 100), 1),
            "avg_irrigation_efficiency_pct": round(
                float(df["irrigation_efficiency_pct"].mean()), 1),
            "most_water_intensive_crop": str(
                df.groupby("crop_type")["water_requirement_mm"].mean().idxmax()),
            "most_efficient_method": str(
                df.groupby("irrigation_method")["irrigation_efficiency_pct"].mean().idxmax()),
        },
        "ml_model_performance": metrics,
        "regional_analysis": (
            df.groupby("state").agg(
                avg_water_req=("water_requirement_mm","mean"),
                avg_efficiency=("irrigation_efficiency_pct","mean"),
                high_stress_pct=("water_stress_level",
                                  lambda x: round((x.isin(["High","Extreme"])).mean()*100,1))
            ).round(2).to_dict(orient="index")
        ),
        "crop_analysis": (
            df.groupby("crop_type").agg(
                avg_water_req=("water_requirement_mm","mean"),
                records=("record_id","count")
            ).round(2).to_dict(orient="index")
        ),
        "recommendations": [
            "🔵 Promote drip & sprinkler irrigation to improve efficiency by 30–50%.",
            "🔵 Implement real-time soil moisture monitoring for precision scheduling.",
            "🔵 Prioritize water allocation to Extreme-stress districts.",
            "🔵 Enforce crop-water quotas for high-demand crops (Rice, Sugarcane).",
            "🔵 Invest in groundwater recharge programs in depleted regions.",
            "🔵 Adopt seasonal crop rotation to balance water demand.",
        ],
    }
    return report


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
