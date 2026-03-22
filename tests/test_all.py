"""
=============================================================
Water Crisis AI – Test Suite
tests/test_all.py
=============================================================
Run: pytest tests/ -v --tb=short
=============================================================
"""

import os, sys, json
import pytest
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS  = os.path.join(BASE, "ml_model", "saved_models")
DATA    = os.path.join(BASE, "dataset", "main_water_data.csv")
METRICS = os.path.join(BASE, "ml_model", "model_metrics.json")

# ═══════════════════════════════════════════
#  UNIT TESTS – DATA
# ═══════════════════════════════════════════
class TestDataset:
    """Unit tests for dataset integrity."""

    def test_dataset_exists(self):
        assert os.path.exists(DATA), "main_water_data.csv not found"

    def test_dataset_shape(self):
        df = pd.read_csv(DATA)
        assert len(df) >= 1000, f"Expected ≥1000 rows, got {len(df)}"
        assert len(df.columns) >= 20, f"Expected ≥20 columns"

    def test_required_columns(self):
        df = pd.read_csv(DATA)
        required = [
            "water_requirement_mm", "water_stress_level",
            "irrigation_efficiency_pct", "rainfall_mm",
            "et0_mm_day", "crop_type", "soil_type",
        ]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_no_missing_targets(self):
        df = pd.read_csv(DATA)
        assert df["water_requirement_mm"].isnull().sum() == 0, "Missing values in target"
        assert df["water_stress_level"].isnull().sum()   == 0, "Missing values in stress label"

    def test_target_range(self):
        df = pd.read_csv(DATA)
        assert df["water_requirement_mm"].min() >= 0, "Negative water requirement found"
        assert df["water_requirement_mm"].max() <= 500, "Unrealistically high water requirement"

    def test_stress_level_classes(self):
        df = pd.read_csv(DATA)
        valid = {"Low", "Moderate", "High", "Extreme"}
        actual = set(df["water_stress_level"].unique())
        assert actual.issubset(valid), f"Unknown stress classes: {actual - valid}"

    def test_efficiency_range(self):
        df = pd.read_csv(DATA)
        assert df["irrigation_efficiency_pct"].between(0, 100).all(), \
            "Irrigation efficiency out of [0,100] range"

    def test_temperature_range(self):
        df = pd.read_csv(DATA)
        assert df["temp_mean_c"].between(-5, 55).all(), "Temperature out of range"

    def test_no_duplicate_ids(self):
        df = pd.read_csv(DATA)
        assert df["record_id"].nunique() == len(df), "Duplicate record_id found"


# ═══════════════════════════════════════════
#  UNIT TESTS – FEATURE ENGINEERING
# ═══════════════════════════════════════════
class TestFeatureEngineering:
    """Tests for feature engineering functions."""

    def setup_method(self):
        self.df = pd.read_csv(DATA)

    def test_vpd_derivation(self):
        """VPD must be non-negative."""
        vpd = (0.6108 * np.exp(17.27 * self.df["temp_mean_c"] / (self.df["temp_mean_c"] + 237.3))
               * (1 - self.df["humidity_pct"] / 100))
        assert (vpd >= 0).all(), "Negative VPD found"

    def test_heat_index_creation(self):
        df = self.df.copy()
        df["heat_index"] = (df["temp_max_c"] + df["humidity_pct"] * 0.55
                            + df["solar_radiation_mj"] * 0.1)
        assert "heat_index" in df.columns
        assert df["heat_index"].notnull().all()

    def test_aridity_index_bounds(self):
        df = self.df.copy()
        df["aridity_index"] = df["rainfall_mm"] / (df["et0_mm_day"] * 30 + 1)
        assert (df["aridity_index"] >= 0).all()

    def test_month_cyclical_encoding(self):
        df = self.df.copy()
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        assert df["month_sin"].between(-1, 1).all()
        assert df["month_cos"].between(-1, 1).all()


# ═══════════════════════════════════════════
#  MODEL TESTS
# ═══════════════════════════════════════════
class TestMLModels:
    """Tests for trained ML models."""

    @pytest.fixture(autouse=True)
    def load_models(self):
        import joblib
        try:
            self.reg  = joblib.load(os.path.join(MODELS, "rf_regressor.pkl"))
            self.cls  = joblib.load(os.path.join(MODELS, "rf_classifier.pkl"))
            self.pre  = joblib.load(os.path.join(MODELS, "preprocessor.pkl"))
            self.lmap = joblib.load(os.path.join(MODELS, "label_map.pkl"))
            self.models_loaded = True
        except:
            self.models_loaded = False

    def _get_sample(self):
        """Build a sample input DataFrame."""
        import pandas as pd, numpy as np
        return pd.DataFrame([{
            "temp_max_c":35,"temp_min_c":22,"temp_mean_c":28.5,
            "humidity_pct":65,"wind_speed_kmh":12,"solar_radiation_mj":18,
            "sunshine_hours":8,"rainfall_mm":5,"soil_moisture_pct":28,
            "vpd_kpa":1.2,"et0_mm_day":5.5,"groundwater_level_m":15,
            "field_area_ha":5,"growth_stage":2,"irrigation_efficiency_pct":65,
            "heat_index":28.5+65*0.55+18*0.1,
            "aridity_index":5/(5.5*30+1),
            "month_sin":np.sin(2*np.pi*6/12),
            "month_cos":np.cos(2*np.pi*6/12),
            "crop_type":"Rice","soil_type":"Alluvial",
            "irrigation_method":"Flood","season":"Kharif",
        }])

    def test_models_loaded(self):
        assert self.models_loaded, "Models not loaded – run train.py first"

    def test_regressor_prediction_range(self):
        if not self.models_loaded: pytest.skip("Models not loaded")
        X = self._get_sample()
        Xt = self.pre.transform(X)
        pred = self.reg.predict(Xt)[0]
        assert 0 <= pred <= 500, f"Prediction {pred} out of expected range [0,500]"

    def test_classifier_valid_class(self):
        if not self.models_loaded: pytest.skip("Models not loaded")
        X = self._get_sample()
        Xt = self.pre.transform(X)
        code = self.cls.predict(Xt)[0]
        label = self.lmap.get(code, "Unknown")
        assert label in ["Low","Moderate","High","Extreme"]

    def test_regressor_non_negative(self):
        if not self.models_loaded: pytest.skip("Models not loaded")
        df = pd.read_csv(DATA)
        from sklearn.model_selection import train_test_split
        import warnings; warnings.filterwarnings("ignore")
        # Just check a few rows
        sample = df.head(50)
        sample["heat_index"]    = (sample["temp_max_c"] + sample["humidity_pct"]*0.55 + sample["solar_radiation_mj"]*0.1)
        sample["aridity_index"] = sample["rainfall_mm"]/(sample["et0_mm_day"]*30+1)
        sample["month_sin"]     = np.sin(2*np.pi*sample["month"]/12)
        sample["month_cos"]     = np.cos(2*np.pi*sample["month"]/12)
        NUM = ["temp_max_c","temp_min_c","temp_mean_c","humidity_pct","wind_speed_kmh",
               "solar_radiation_mj","sunshine_hours","rainfall_mm","soil_moisture_pct",
               "vpd_kpa","et0_mm_day","groundwater_level_m","field_area_ha","growth_stage",
               "irrigation_efficiency_pct","heat_index","aridity_index","month_sin","month_cos"]
        CAT = ["crop_type","soil_type","irrigation_method","season"]
        Xt = self.pre.transform(sample[NUM+CAT])
        preds = self.reg.predict(Xt)
        assert (preds >= 0).all(), "Regressor returned negative predictions"

    def test_classifier_proba_sums_to_one(self):
        if not self.models_loaded: pytest.skip("Models not loaded")
        X = self._get_sample()
        Xt = self.pre.transform(X)
        proba = self.cls.predict_proba(Xt)[0]
        assert abs(proba.sum() - 1.0) < 1e-5, f"Proba sum {proba.sum()} ≠ 1.0"

    def test_model_metrics_file(self):
        if not os.path.exists(METRICS): pytest.skip("Metrics file not found")
        with open(METRICS) as f:
            m = json.load(f)
        assert "regression" in m
        assert "classification" in m
        rf_r2 = m["regression"]["Random Forest"]["R2"]
        assert rf_r2 > 0.80, f"R² {rf_r2} below 0.80 threshold"

    def test_directionality_temperature(self):
        """Higher temperature → higher water requirement."""
        if not self.models_loaded: pytest.skip("Models not loaded")
        import numpy as np
        for t_low, t_high in [(20,25),(25,35),(30,42)]:
            rows = []
            for t in [t_low, t_high]:
                rows.append({
                    "temp_max_c":t+7,"temp_min_c":t-7,"temp_mean_c":t,
                    "humidity_pct":65,"wind_speed_kmh":12,"solar_radiation_mj":18,
                    "sunshine_hours":8,"rainfall_mm":5,"soil_moisture_pct":28,
                    "vpd_kpa":0.6108*np.exp(17.27*t/(t+237.3))*0.35,
                    "et0_mm_day":0.0023*18*(t+17.8)*np.sqrt(14),
                    "groundwater_level_m":15,"field_area_ha":5,"growth_stage":2,
                    "irrigation_efficiency_pct":65,
                    "heat_index":t+65*0.55+18*0.1,
                    "aridity_index":5/(0.0023*18*(t+17.8)*np.sqrt(14)*30+1),
                    "month_sin":np.sin(2*np.pi*6/12),"month_cos":np.cos(2*np.pi*6/12),
                    "crop_type":"Rice","soil_type":"Alluvial",
                    "irrigation_method":"Flood","season":"Kharif",
                })
            X = pd.DataFrame(rows)
            NUM = ["temp_max_c","temp_min_c","temp_mean_c","humidity_pct","wind_speed_kmh",
                   "solar_radiation_mj","sunshine_hours","rainfall_mm","soil_moisture_pct",
                   "vpd_kpa","et0_mm_day","groundwater_level_m","field_area_ha","growth_stage",
                   "irrigation_efficiency_pct","heat_index","aridity_index","month_sin","month_cos"]
            CAT = ["crop_type","soil_type","irrigation_method","season"]
            Xt = self.pre.transform(X[NUM+CAT])
            preds = self.reg.predict(Xt)
            # Higher temp should generally → higher or same water req
            # (allow 10% tolerance for tree model noise)
            assert preds[1] >= preds[0] * 0.90, \
                f"Expected higher water req at T={t_high} vs T={t_low}, got {preds[1]:.1f} vs {preds[0]:.1f}"


# ═══════════════════════════════════════════
#  API TESTS  (requires app.py running)
# ═══════════════════════════════════════════
class TestAPI:
    """Integration tests for FastAPI endpoints."""

    @pytest.fixture(autouse=True)
    def http_client(self):
        try:
            from fastapi.testclient import TestClient
            sys.path.insert(0, BASE)
            from app import app
            self.client = TestClient(app)
            self.available = True
        except Exception as e:
            self.available = False

    def test_health_endpoint(self):
        if not self.available: pytest.skip("App not importable")
        r = self.client.get("/health")
        assert r.status_code == 200
        d = r.json()
        assert d["status"] == "healthy"
        assert "timestamp" in d

    def test_predict_valid_input(self):
        if not self.available: pytest.skip("App not importable")
        payload = {
            "temp_max_c":35,"temp_min_c":22,"temp_mean_c":28.5,
            "humidity_pct":65,"wind_speed_kmh":12,"solar_radiation_mj":18,
            "sunshine_hours":8,"rainfall_mm":5,"soil_moisture_pct":28,
            "vpd_kpa":1.2,"et0_mm_day":5.5,"groundwater_level_m":15,
            "field_area_ha":5,"growth_stage":2,"irrigation_efficiency_pct":65,
            "month":6,"crop_type":"Rice","soil_type":"Alluvial",
            "irrigation_method":"Flood","season":"Kharif",
        }
        r = self.client.post("/predict", json=payload)
        assert r.status_code == 200
        d = r.json()
        assert "prediction" in d
        assert "water_requirement_mm" in d["prediction"]
        assert "water_stress_level" in d["prediction"]
        assert d["prediction"]["water_requirement_mm"] >= 0

    def test_predict_invalid_humidity(self):
        if not self.available: pytest.skip("App not importable")
        payload = {
            "temp_max_c":35,"temp_min_c":22,"temp_mean_c":28.5,
            "humidity_pct":150,  # invalid: >100
            "wind_speed_kmh":12,"solar_radiation_mj":18,"sunshine_hours":8,
            "rainfall_mm":5,"soil_moisture_pct":28,"vpd_kpa":1.2,"et0_mm_day":5.5,
            "groundwater_level_m":15,"field_area_ha":5,"growth_stage":2,
            "irrigation_efficiency_pct":65,"month":6,"crop_type":"Rice",
            "soil_type":"Alluvial","irrigation_method":"Flood","season":"Kharif",
        }
        r = self.client.post("/predict", json=payload)
        assert r.status_code == 422, "Expected 422 for invalid humidity"

    def test_analyze_endpoint(self):
        if not self.available: pytest.skip("App not importable")
        r = self.client.get("/analyze")
        assert r.status_code == 200
        d = r.json()
        assert "water_requirement_mm" in d
        assert "stress_distribution" in d

    def test_dashboard_endpoint(self):
        if not self.available: pytest.skip("App not importable")
        r = self.client.get("/dashboard")
        assert r.status_code == 200
        d = r.json()
        assert "kpis" in d
        assert "crop_demand" in d
        assert d["kpis"]["total_records"] > 0

    def test_report_endpoint(self):
        if not self.available: pytest.skip("App not importable")
        r = self.client.get("/report")
        assert r.status_code == 200
        d = r.json()
        assert "executive_summary" in d
        assert "recommendations" in d
        assert len(d["recommendations"]) > 0

    def test_models_endpoint(self):
        if not self.available: pytest.skip("App not importable")
        r = self.client.get("/models")
        assert r.status_code == 200
        d = r.json()
        assert "models" in d
        assert len(d["models"]) >= 2

    def test_predict_risk_indicator_returned(self):
        if not self.available: pytest.skip("App not importable")
        payload = {
            "temp_max_c":35,"temp_min_c":22,"temp_mean_c":28.5,"humidity_pct":65,
            "wind_speed_kmh":12,"solar_radiation_mj":18,"sunshine_hours":8,
            "rainfall_mm":5,"soil_moisture_pct":28,"vpd_kpa":1.2,"et0_mm_day":5.5,
            "groundwater_level_m":15,"field_area_ha":5,"growth_stage":2,
            "irrigation_efficiency_pct":65,"month":6,"crop_type":"Rice",
            "soil_type":"Alluvial","irrigation_method":"Flood","season":"Kharif",
        }
        r = self.client.post("/predict", json=payload)
        d = r.json()
        assert "risk_indicator" in d
        assert d["risk_indicator"]["color"] in ["green","yellow","orange","red"]


# ═══════════════════════════════════════════
#  PERFORMANCE TESTS
# ═══════════════════════════════════════════
class TestPerformance:
    """Tests model meets performance KPIs."""

    def test_rf_r2_above_threshold(self):
        if not os.path.exists(METRICS): pytest.skip("Metrics file not found")
        with open(METRICS) as f:
            m = json.load(f)
        r2 = m["regression"]["Random Forest"]["R2"]
        assert r2 >= 0.90, f"Random Forest R²={r2} below KPI threshold of 0.90"

    def test_rf_mae_below_threshold(self):
        if not os.path.exists(METRICS): pytest.skip("Metrics file not found")
        with open(METRICS) as f:
            m = json.load(f)
        mae = m["regression"]["Random Forest"]["MAE"]
        assert mae <= 15.0, f"Random Forest MAE={mae} above threshold of 15 mm"

    def test_classifier_accuracy(self):
        if not os.path.exists(METRICS): pytest.skip("Metrics file not found")
        with open(METRICS) as f:
            m = json.load(f)
        acc = m["classification"]["Random Forest"]["Accuracy"]
        assert acc >= 0.85, f"Classifier accuracy={acc} below KPI of 0.85"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
