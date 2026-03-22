"""
=============================================================
Water Crisis and Irrigation Inefficiency Analysis
Dataset Generator
Author: AIML Mini Project Team
College: Sphoorthy Engineering College
Year/Sem: III / II (AY 2025-26)
=============================================================
Generates realistic synthetic datasets for:
1. main_water_data.csv   - Primary ML training dataset
2. rainfall_data.csv     - Historical rainfall by district
3. crop_data.csv         - Crop-wise water consumption
4. irrigation_data.csv   - Irrigation efficiency records
5. water_usage_data.csv  - Sector-wise water usage
=============================================================
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# Reproducibility
np.random.seed(42)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
STATES = [
    "Telangana", "Andhra Pradesh", "Maharashtra", "Karnataka",
    "Rajasthan", "Gujarat", "Punjab", "Haryana",
    "Uttar Pradesh", "Madhya Pradesh", "Tamil Nadu", "Bihar"
]

DISTRICTS = {
    "Telangana":       ["Hyderabad", "Warangal", "Nizamabad", "Karimnagar", "Khammam"],
    "Andhra Pradesh":  ["Vijayawada", "Visakhapatnam", "Guntur", "Kurnool", "Nellore"],
    "Maharashtra":     ["Pune", "Nashik", "Aurangabad", "Nagpur", "Solapur"],
    "Karnataka":       ["Bengaluru", "Mysuru", "Hubli", "Belagavi", "Kalaburagi"],
    "Rajasthan":       ["Jaipur", "Jodhpur", "Udaipur", "Bikaner", "Ajmer"],
    "Gujarat":         ["Ahmedabad", "Surat", "Vadodara", "Rajkot", "Bhavnagar"],
    "Punjab":          ["Ludhiana", "Amritsar", "Jalandhar", "Patiala", "Bathinda"],
    "Haryana":         ["Gurugram", "Faridabad", "Ambala", "Karnal", "Hisar"],
    "Uttar Pradesh":   ["Lucknow", "Kanpur", "Agra", "Varanasi", "Allahabad"],
    "Madhya Pradesh":  ["Bhopal", "Indore", "Gwalior", "Jabalpur", "Ujjain"],
    "Tamil Nadu":      ["Chennai", "Coimbatore", "Madurai", "Tiruchirappalli", "Salem"],
    "Bihar":           ["Patna", "Gaya", "Muzaffarpur", "Bhagalpur", "Darbhanga"],
}

CROP_TYPES  = ["Rice", "Wheat", "Cotton", "Sugarcane", "Maize", "Soybean", "Pulses", "Vegetables"]
SOIL_TYPES  = ["Clay", "Sandy Loam", "Black Cotton", "Red Laterite", "Alluvial"]
SEASONS     = ["Kharif", "Rabi", "Zaid"]
IRR_METHODS = ["Flood", "Drip", "Sprinkler", "Furrow", "Sub-Surface Drip"]
SECTORS     = ["Agriculture", "Industry", "Domestic", "Livestock", "Horticulture"]

N_MAIN      = 2000  # rows for primary ML dataset
N_RAIN      = 1200  # rows for rainfall dataset
N_CROP      = 800
N_IRR       = 1000
N_USAGE     = 600

# ─────────────────────────────────────────────
# 1. MAIN WATER DATASET  (primary ML target)
# ─────────────────────────────────────────────
def generate_main_dataset(n=N_MAIN):
    """
    Primary dataset for irrigation demand prediction & water-stress classification.
    Target variables:
        - water_requirement_mm  (regression)
        - water_stress_level    (classification: Low / Moderate / High / Extreme)
        - irrigation_efficiency (regression, 0–100 %)
    """
    rows = []
    for i in range(n):
        state    = np.random.choice(STATES)
        district = np.random.choice(DISTRICTS[state])
        year     = np.random.randint(2015, 2025)
        month    = np.random.randint(1, 13)
        if month in [6,7,8,9,10]:
            season = "Kharif"
        elif month in [11,12,1,2,3]:
            season = "Rabi"
        else:
            season = "Zaid"

        # ── Meteorological features ──────────────────
        temp_max     = np.random.uniform(20, 48)
        temp_min     = temp_max - np.random.uniform(5, 15)
        temp_mean    = (temp_max + temp_min) / 2
        humidity     = np.random.uniform(20, 95)
        wind_speed   = np.random.uniform(2, 35)
        solar_rad    = np.random.uniform(8, 28)
        sunshine_hrs = np.random.uniform(3, 12)
        rainfall_mm  = max(0, np.random.exponential(30) if season == "Kharif"
                                                         else np.random.exponential(8))

        # ── Soil & crop ──────────────────────────────
        soil_type    = np.random.choice(SOIL_TYPES)
        crop_type    = np.random.choice(CROP_TYPES)
        growth_stage = np.random.randint(1, 5)        # 1=initial … 4=late
        field_area   = np.random.uniform(0.5, 50)     # hectares

        # Soil moisture (depends on soil + rain)
        soil_moisture_base = {"Clay": 35, "Alluvial": 30,
                               "Black Cotton": 28, "Sandy Loam": 20, "Red Laterite": 18}
        soil_moisture = (soil_moisture_base[soil_type]
                         + rainfall_mm * 0.15
                         + np.random.normal(0, 3))
        soil_moisture = np.clip(soil_moisture, 5, 55)

        # ── Physics-based ET0 (simplified Penman-Monteith) ───
        vpd = (0.6108 * np.exp(17.27 * temp_mean / (temp_mean + 237.3))
               * (1 - humidity / 100))
        et0 = max(0.5, (0.0023 * solar_rad * (temp_mean + 17.8)
                        * np.sqrt(temp_max - temp_min)
                        + 0.5 * wind_speed * vpd * 0.1
                        + np.random.normal(0, 0.3)))

        # Crop coefficient (Kc)
        kc_map = {"Rice": 1.20, "Wheat": 1.05, "Cotton": 1.10,
                  "Sugarcane": 1.25, "Maize": 1.0, "Soybean": 1.05,
                  "Pulses": 0.90, "Vegetables": 0.95}
        kc = kc_map[crop_type] * (0.85 + 0.05 * growth_stage)
        et_crop = et0 * kc

        # Effective rainfall
        eff_rain = min(rainfall_mm * 0.75, et_crop)

        # Water requirement
        water_req = max(0, (et_crop - eff_rain) * 10 + np.random.normal(0, 5))
        water_req = round(np.clip(water_req, 0, 350), 2)

        # Irrigation efficiency (drip > sprinkler > furrow > flood)
        eff_base  = {"Drip": 88, "Sprinkler": 80, "Sub-Surface Drip": 92,
                     "Furrow": 65, "Flood": 45}
        irr_method= np.random.choice(IRR_METHODS)
        irr_eff   = round(np.clip(
            eff_base[irr_method] + np.random.normal(0, 4), 30, 98), 1)

        # Groundwater level (m below ground)
        gw_level  = round(np.clip(
            np.random.normal(15, 8) + (year - 2015) * 0.4, 2, 60), 1)

        # Annual withdrawal (MCM)
        ann_with  = round(field_area * water_req * 0.01 + np.random.normal(0, 2), 2)

        # ── Target: water stress level ───────────────
        stress_score = (
            (water_req / 200) * 0.35
            + ((100 - irr_eff) / 100) * 0.25
            + (gw_level / 60) * 0.25
            + (1 - rainfall_mm / 250) * 0.15
        )
        if stress_score < 0.25:
            wsl = "Low"
        elif stress_score < 0.50:
            wsl = "Moderate"
        elif stress_score < 0.75:
            wsl = "High"
        else:
            wsl = "Extreme"

        rows.append({
            "record_id":            i + 1,
            "state":                state,
            "district":             district,
            "year":                 year,
            "month":                month,
            "season":               season,
            "crop_type":            crop_type,
            "soil_type":            soil_type,
            "growth_stage":         growth_stage,
            "field_area_ha":        round(field_area, 2),
            "irrigation_method":    irr_method,
            "temp_max_c":           round(temp_max, 1),
            "temp_min_c":           round(temp_min, 1),
            "temp_mean_c":          round(temp_mean, 1),
            "humidity_pct":         round(humidity, 1),
            "wind_speed_kmh":       round(wind_speed, 1),
            "solar_radiation_mj":   round(solar_rad, 2),
            "sunshine_hours":       round(sunshine_hrs, 1),
            "rainfall_mm":          round(rainfall_mm, 1),
            "soil_moisture_pct":    round(soil_moisture, 1),
            "vpd_kpa":              round(vpd, 3),
            "et0_mm_day":           round(et0, 2),
            "groundwater_level_m":  gw_level,
            "annual_withdrawal_mcm":ann_with,
            "irrigation_efficiency_pct": irr_eff,
            "water_requirement_mm": water_req,    # ← regression target
            "water_stress_level":   wsl,          # ← classification target
        })

    df = pd.DataFrame(rows)
    print(f"[✓] Main dataset: {len(df)} rows × {len(df.columns)} columns")
    return df


# ─────────────────────────────────────────────
# 2. RAINFALL DATASET
# ─────────────────────────────────────────────
def generate_rainfall_dataset(n=N_RAIN):
    rows = []
    for i in range(n):
        state    = np.random.choice(STATES)
        district = np.random.choice(DISTRICTS[state])
        year     = np.random.randint(2010, 2025)
        month    = np.random.randint(1, 13)

        # Simulate realistic monthly rainfall
        monsoon_peak = 120 if state in ["Telangana","Andhra Pradesh","Maharashtra"] else 80
        base_rain = (
            monsoon_peak * np.random.uniform(0.6,1.4) if month in [6,7,8,9]
            else np.random.uniform(0, 30)
        )
        actual_rain = max(0, base_rain + np.random.normal(0, 15))
        normal_rain = base_rain * np.random.uniform(0.85, 1.15)
        departure   = actual_rain - normal_rain

        rows.append({
            "record_id":         i + 1,
            "state":             state,
            "district":          district,
            "year":              year,
            "month":             month,
            "actual_rainfall_mm":round(actual_rain, 1),
            "normal_rainfall_mm":round(normal_rain, 1),
            "departure_mm":      round(departure, 1),
            "departure_pct":     round((departure / (normal_rain+1)) * 100, 1),
            "rainy_days":        int(np.clip(actual_rain / 6, 0, 28)),
            "drought_year":      1 if departure < -40 else 0,
        })

    df = pd.DataFrame(rows)
    print(f"[✓] Rainfall dataset: {len(df)} rows")
    return df


# ─────────────────────────────────────────────
# 3. CROP DATA
# ─────────────────────────────────────────────
def generate_crop_dataset(n=N_CROP):
    rows = []
    base_water = {
        "Rice": 1200, "Wheat": 450, "Cotton": 700, "Sugarcane": 2000,
        "Maize": 500, "Soybean": 450, "Pulses": 350, "Vegetables": 400,
    }
    for i in range(n):
        state    = np.random.choice(STATES)
        crop     = np.random.choice(CROP_TYPES)
        year     = np.random.randint(2015, 2025)
        season   = np.random.choice(SEASONS)
        area_ha  = round(np.random.uniform(100, 50000), 1)
        prod_ton = round(area_ha * np.random.uniform(1.5, 8.0), 1)
        yield_   = round(prod_ton / area_ha, 2)

        wq_req   = base_water[crop] * np.random.uniform(0.8, 1.2)
        wq_used  = wq_req * np.random.uniform(0.9, 1.4)   # over/under use
        wq_eff   = round((wq_req / wq_used) * 100, 1)

        rows.append({
            "record_id":             i + 1,
            "state":                 state,
            "crop_type":             crop,
            "season":                season,
            "year":                  year,
            "sown_area_ha":          area_ha,
            "production_tonnes":     prod_ton,
            "yield_t_per_ha":        yield_,
            "water_req_mm":          round(wq_req, 1),
            "water_used_mm":         round(wq_used, 1),
            "water_use_efficiency":  wq_eff,
            "fertilizer_kg_ha":      round(np.random.uniform(80, 300), 1),
            "pesticide_kg_ha":       round(np.random.uniform(0.5, 5), 2),
        })

    df = pd.DataFrame(rows)
    print(f"[✓] Crop dataset: {len(df)} rows")
    return df


# ─────────────────────────────────────────────
# 4. IRRIGATION DATA
# ─────────────────────────────────────────────
def generate_irrigation_dataset(n=N_IRR):
    eff_lookup = {
        "Drip": (82, 95), "Sprinkler": (72, 88),
        "Sub-Surface Drip": (88, 97), "Furrow": (55, 72), "Flood": (35, 60),
    }
    rows = []
    for i in range(n):
        state   = np.random.choice(STATES)
        method  = np.random.choice(IRR_METHODS)
        lo, hi  = eff_lookup[method]
        eff     = round(np.random.uniform(lo, hi), 1)

        rows.append({
            "record_id":            i + 1,
            "state":                state,
            "district":             np.random.choice(DISTRICTS[state]),
            "irrigation_method":    method,
            "scheme_type":          np.random.choice(["Canal","Tube Well","Tank","Drip Scheme","Watershed"]),
            "command_area_ha":      round(np.random.uniform(10, 5000), 1),
            "irrigated_area_ha":    round(np.random.uniform(8, 4800), 1),
            "water_released_mcm":   round(np.random.uniform(0.5, 50), 2),
            "water_utilized_mcm":   round(np.random.uniform(0.4, 45), 2),
            "efficiency_pct":       eff,
            "loss_pct":             round(100 - eff, 1),
            "conveyance_loss_pct":  round(np.random.uniform(5, 30), 1),
            "field_application_loss_pct": round(np.random.uniform(3, 25), 1),
            "year":                 np.random.randint(2015, 2025),
            "season":               np.random.choice(SEASONS),
        })

    df = pd.DataFrame(rows)
    print(f"[✓] Irrigation dataset: {len(df)} rows")
    return df


# ─────────────────────────────────────────────
# 5. WATER USAGE DATA
# ─────────────────────────────────────────────
def generate_water_usage_dataset(n=N_USAGE):
    rows = []
    for i in range(n):
        state  = np.random.choice(STATES)
        year   = np.random.randint(2015, 2025)
        usage  = {s: round(np.random.uniform(10, 500), 2) for s in SECTORS}
        total  = round(sum(usage.values()), 2)
        rows.append({
            "record_id":        i + 1,
            "state":            state,
            "year":             year,
            "agri_usage_bcm":   usage["Agriculture"],
            "industry_usage_bcm": usage["Industry"],
            "domestic_usage_bcm": usage["Domestic"],
            "livestock_usage_bcm": usage["Livestock"],
            "horticulture_usage_bcm": usage["Horticulture"],
            "total_usage_bcm":  total,
            "per_capita_usage_lpd": round(np.random.uniform(80, 250), 1),
            "groundwater_share_pct": round(np.random.uniform(25, 75), 1),
            "surface_water_share_pct": round(np.random.uniform(25, 75), 1),
            "treated_water_reuse_pct": round(np.random.uniform(2, 25), 1),
        })

    df = pd.DataFrame(rows)
    print(f"[✓] Water usage dataset: {len(df)} rows")
    return df


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))

    main_df       = generate_main_dataset()
    rainfall_df   = generate_rainfall_dataset()
    crop_df       = generate_crop_dataset()
    irrigation_df = generate_irrigation_dataset()
    usage_df      = generate_water_usage_dataset()

    main_df.to_csv(       os.path.join(out_dir, "main_water_data.csv"),      index=False)
    rainfall_df.to_csv(   os.path.join(out_dir, "rainfall_data.csv"),        index=False)
    crop_df.to_csv(       os.path.join(out_dir, "crop_data.csv"),            index=False)
    irrigation_df.to_csv( os.path.join(out_dir, "irrigation_data.csv"),      index=False)
    usage_df.to_csv(      os.path.join(out_dir, "water_usage_data.csv"),     index=False)

    print("\n[✓] All 5 datasets saved to:", out_dir)
    print(f"\nMain dataset columns:\n{list(main_df.columns)}")
    print(f"\nClass distribution (water_stress_level):\n{main_df['water_stress_level'].value_counts()}")
