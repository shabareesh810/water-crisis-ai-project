# 💧 Water Crisis and Irrigation Inefficiency Analysis using Machine Learning

**B.Tech AIML Mini Project** | Sphoorthy Engineering College (JNTUH)
**Subject Code:** S23AM606PC | **AY:** 2025–26 | **III Year / II Semester**

---

## 🌟 Project Overview

An end-to-end industrial-grade AI/ML system that analyzes water crisis patterns and irrigation inefficiencies across 12 Indian states using supervised machine learning. The system predicts daily irrigation water requirements, classifies regional water stress levels, and recommends optimal irrigation strategies.

### Key Results
| Model | Task | Metric | Score |
|-------|------|--------|-------|
| Random Forest | Regression | R² Score | **0.941** |
| Random Forest | Regression | MAE | **6.01 mm** |
| Decision Tree | Classification | F1 Score | **0.820** |
| Random Forest | Classification | Accuracy | **91.75%** |

---

## 📁 Folder Structure

```
water_crisis_ai_project/
├── app.py                    ← FastAPI backend (8 endpoints)
├── train.py                  ← ML training pipeline
├── dashboard.py              ← Streamlit analytics dashboard
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── generate_dataset.py   ← Generates all 5 CSV datasets
│   ├── main_water_data.csv   ← Primary ML dataset (2,000 records)
│   ├── rainfall_data.csv     ← Monthly rainfall (1,200 records)
│   ├── crop_data.csv         ← Crop-wise water usage (800 records)
│   ├── irrigation_data.csv   ← Irrigation efficiency (1,000 records)
│   └── water_usage_data.csv  ← Sector-wise usage (600 records)
│
├── ml_model/
│   ├── saved_models/
│   │   ├── rf_regressor.pkl    ← Best regression model
│   │   ├── rf_classifier.pkl   ← Best classification model
│   │   ├── preprocessor.pkl    ← Fitted scaler + encoder
│   │   └── label_map.pkl       ← Stress level label mapping
│   ├── plots/                  ← 10+ EDA and evaluation plots
│   └── model_metrics.json      ← All model performance metrics
│
├── frontend/
│   ├── index.html            ← Home page
│   ├── predict.html          ← Prediction form + results
│   ├── dashboard.html        ← Chart.js analytics dashboard
│   ├── report.html           ← Project summary report
│   ├── css/style.css         ← Custom stylesheet
│   └── js/main.js            ← Shared JavaScript
│
├── tests/
│   └── test_all.py           ← 20+ unit, model, API tests
│
├── mlops/
│   ├── docker/
│   │   ├── Dockerfile              ← API server image
│   │   ├── Dockerfile.streamlit    ← Dashboard image
│   │   └── docker-compose.yml      ← Full stack compose
│   ├── github_actions/
│   │   └── ci_cd.yml               ← GitHub Actions pipeline
│   ├── mlflow_tracking.py          ← MLflow experiment logging
│   ├── dvc.yaml                    ← DVC pipeline definition
│   └── params.yaml                 ← Tunable parameters
│
├── data_processing/          ← Data engineering modules
└── reports/                  ← Generated report outputs
```

---

## ⚡ Quick Start

### Prerequisites
```bash
Python 3.11+
pip install -r requirements.txt
```

### 1️⃣ Generate Datasets
```bash
python dataset/generate_dataset.py
```
Creates 5 CSV files totaling ~5,600 realistic records.

### 2️⃣ Train ML Models
```bash
python train.py
```
Trains 6 models (3 regression + 3 classification), saves best models, generates 10 plots.

### 3️⃣ Start Backend API
```bash
python app.py
# or:
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
API docs: http://localhost:8000/docs

### 4️⃣ Open Frontend
Open `frontend/index.html` in your browser.
For full functionality, serve it:
```bash
cd frontend && python -m http.server 3000
# Visit: http://localhost:3000
```

### 5️⃣ Launch Streamlit Dashboard
```bash
streamlit run dashboard.py
# Visit: http://localhost:8501
```

### 6️⃣ Run Tests
```bash
pytest tests/ -v --tb=short
```

---

## 🐳 Docker Deployment

### Single container (API only)
```bash
cd mlops/docker
docker build -f Dockerfile -t water-crisis-ai ../../
docker run -p 8000:8000 water-crisis-ai
```

### Full stack (API + MLflow + Dashboard)
```bash
cd mlops/docker
docker-compose up --build
```
| Service | URL |
|---------|-----|
| API | http://localhost:8000 |
| API Docs | http://localhost:8000/docs |
| MLflow UI | http://localhost:5000 |
| Dashboard | http://localhost:8501 |

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | System health check |
| `GET` | `/models` | Model info & metrics |
| `POST` | `/predict` | Single field prediction |
| `POST` | `/predict/batch` | Batch predictions |
| `POST` | `/upload` | Upload CSV for analysis |
| `GET` | `/analyze` | Dataset statistics |
| `GET` | `/dashboard` | All chart data |
| `GET` | `/report` | Summary report |

### Example: Predict Water Requirement
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "crop_type": "Rice",
    "soil_type": "Alluvial",
    "irrigation_method": "Flood",
    "season": "Kharif",
    "temp_max_c": 38,
    "temp_min_c": 24,
    "temp_mean_c": 31,
    "humidity_pct": 70,
    "wind_speed_kmh": 14,
    "solar_radiation_mj": 20,
    "sunshine_hours": 9,
    "rainfall_mm": 8,
    "soil_moisture_pct": 30,
    "vpd_kpa": 1.4,
    "et0_mm_day": 6.2,
    "groundwater_level_m": 18,
    "field_area_ha": 3,
    "growth_stage": 2,
    "irrigation_efficiency_pct": 45,
    "month": 7
  }'
```

### Sample Response
```json
{
  "prediction": {
    "water_requirement_mm": 127.4,
    "water_stress_level": "High",
    "stress_probability": {
      "Low": 0.04, "Moderate": 0.18, "High": 0.61, "Extreme": 0.17
    }
  },
  "risk_indicator": {
    "color": "orange", "hex": "#f07d29", "icon": "🟠", "alert": true
  },
  "recommendation": "🚨 Apply 127.4 mm irrigation immediately. ⚡ Consider switching to Drip or Sprinkler to save 30-50% water."
}
```

---

## 🤖 ML Models

### Features Used (22 features)
| Category | Features |
|----------|---------|
| Temperature | temp_max_c, temp_min_c, temp_mean_c |
| Atmospheric | humidity_pct, wind_speed_kmh, solar_radiation_mj, sunshine_hours, vpd_kpa |
| Water | rainfall_mm, soil_moisture_pct, et0_mm_day, groundwater_level_m |
| Farm | field_area_ha, growth_stage, irrigation_efficiency_pct |
| Engineered | heat_index, aridity_index, month_sin, month_cos |
| Categorical | crop_type, soil_type, irrigation_method, season |

### Model Comparison – Regression
| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Linear Regression | 19.67 | 25.08 | 0.531 |
| Decision Tree | 7.55 | 11.50 | 0.901 |
| **Random Forest** ✅ | **6.01** | **8.87** | **0.941** |

### Model Comparison – Classification
| Model | Accuracy | F1 (macro) |
|-------|----------|------------|
| Logistic Regression | 87.75% | 0.788 |
| **Decision Tree** ✅ | **90.75%** | **0.820** |
| Random Forest | 91.75% | 0.678 |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   DATA SOURCES                          │
│  NASA POWER API │ FAO Tables │ IMD │ CGWB │ Generated   │
└────────────────────────┬────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────┐
│             DATA ENGINEERING PIPELINE                   │
│  generate_dataset.py → Cleaning → Encoding → Splitting  │
└────────────────────────┬────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────┐
│               ML TRAINING (train.py)                    │
│  Feature Engineering → Model Training → Evaluation      │
│  Linear Reg │ Decision Tree │ Random Forest (×2 tasks)  │
└────────────────────────┬────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────┐
│          MODEL REGISTRY (ml_model/saved_models/)        │
│  rf_regressor.pkl │ rf_classifier.pkl │ preprocessor.pkl│
└────────────────────────┬────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────┐
│              FASTAPI BACKEND (app.py :8000)             │
│  /predict │ /analyze │ /dashboard │ /report │ /upload   │
└───────┬────────────────────────────────────┬────────────┘
        ▼                                    ▼
┌────────────────┐                  ┌─────────────────────┐
│  HTML Frontend │                  │ Streamlit Dashboard  │
│  (4 pages)     │                  │  (dashboard.py:8501) │
└────────────────┘                  └─────────────────────┘
```

---

## 📊 EDA Plots Generated

| Plot | Description |
|------|-------------|
| `bar_water_by_crop.png` | Avg water requirement per crop type |
| `line_monthly_et0.png` | Monthly ET₀ trend across 12 months |
| `pie_stress_distribution.png` | Water stress level distribution |
| `scatter_rain_vs_req.png` | Rainfall vs water requirement (colored by stress) |
| `heatmap_correlation.png` | Feature correlation matrix |
| `bar_efficiency_method.png` | Irrigation efficiency by method |
| `box_req_by_season.png` | Water req distribution by season |
| `reg_actual_vs_pred.png` | All 3 regression models: actual vs predicted |
| `reg_model_comparison.png` | MAE/RMSE/R² comparison bar chart |
| `cls_confusion_matrix.png` | Random Forest confusion matrix |
| `cls_model_comparison.png` | Classification metrics comparison |
| `feature_importance.png` | Top 15 feature importances |

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test classes
pytest tests/test_all.py::TestDataset -v
pytest tests/test_all.py::TestMLModels -v
pytest tests/test_all.py::TestAPI -v
pytest tests/test_all.py::TestPerformance -v

# With coverage
pytest tests/ --cov=. --cov-report=html
```

**Tests covered:**
- ✅ 9 Dataset integrity tests
- ✅ 4 Feature engineering tests
- ✅ 7 ML model tests (including directional invariance)
- ✅ 8 API endpoint tests
- ✅ 3 Performance KPI gate tests

---

## 🚀 Cloud Deployment (AWS EC2)

```bash
# On your EC2 instance (Ubuntu 22.04):
sudo apt update && sudo apt install -y docker.io docker-compose

# Clone repository
git clone https://github.com/your-org/water-crisis-ai.git
cd water-crisis-ai

# Generate data + train models
pip install -r requirements.txt
python dataset/generate_dataset.py
python train.py

# Start with Docker Compose
cd mlops/docker
docker-compose up -d

# Access:
# API:       http://<EC2_IP>:8000
# MLflow:    http://<EC2_IP>:5000
# Dashboard: http://<EC2_IP>:8501
```

---

## 🔑 Risk Indicator System

| Indicator | Stress Level | Water Req | Action |
|-----------|-------------|-----------|--------|
| 🟢 Green  | Low         | < 60 mm   | Normal irrigation |
| 🟡 Yellow | Moderate    | 60–120 mm | Monitor closely |
| 🟠 Orange | High        | 120–200 mm| Immediate action |
| 🔴 Red    | Extreme     | > 200 mm  | Crisis response |

---

## 👥 Team & Acknowledgements

- **Institution:** Sphoorthy Engineering College, Hyderabad (Affiliated to JNTUH)
- **Department:** CSE – Artificial Intelligence & Machine Learning
- **Subject:** S23AM606PC – Mini Project Work (2 Credits)
- **Academic Year:** 2025–26 | III Year / II Semester
- **Project Expo:** 23 March 2026

**Data References:**
- FAO-56 Penman-Monteith ET₀ Equation
- NASA POWER Meteorological API
- CGWB Groundwater Level Data
- NITI Aayog Composite Water Management Index

---

*Built with 💙 using Python · FastAPI · scikit-learn · Chart.js · Streamlit · Docker*
