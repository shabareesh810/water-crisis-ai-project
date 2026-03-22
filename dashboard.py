"""
=============================================================
Water Crisis AI – Streamlit Analytics Dashboard
dashboard.py
=============================================================
Run: streamlit run dashboard.py
=============================================================
"""
import os, sys
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
st.set_page_config(
    page_title  = "Water Crisis AI",
    page_icon   = "💧",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

BASE    = os.path.dirname(os.path.abspath(__file__))
DATA    = os.path.join(BASE, "dataset", "main_water_data.csv")
RAIN    = os.path.join(BASE, "dataset", "rainfall_data.csv")
CROP    = os.path.join(BASE, "dataset", "crop_data.csv")
IRR     = os.path.join(BASE, "dataset", "irrigation_data.csv")
MODELS  = os.path.join(BASE, "ml_model", "saved_models")
PLOTS   = os.path.join(BASE, "ml_model", "plots")

PALETTE = ["#1a6fa8","#27a6dc","#56c8e1","#8edce6","#0fbf8a","#f0c929","#f07d29","#e03b24"]

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"]{background:#0a1929}
[data-testid="stSidebar"]{background:#0d2137}
h1,h2,h3{font-family:'Segoe UI',sans-serif}
.metric-box{background:#112236;border:1px solid rgba(39,166,220,.2);border-radius:10px;padding:16px 20px;text-align:center}
.metric-val{font-size:1.9rem;font-weight:800;color:#27a6dc}
.metric-lbl{font-size:.8rem;color:#7ba8c4}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
@st.cache_data
def load():
    df   = pd.read_csv(DATA)
    rain = pd.read_csv(RAIN)
    crop = pd.read_csv(CROP)
    irr  = pd.read_csv(IRR)
    # Encode stress for scatter color
    stress_map = {"Low":0,"Moderate":1,"High":2,"Extreme":3}
    df["stress_encoded"] = df["water_stress_level"].map(stress_map).fillna(1).astype(int)
    return df, rain, crop, irr

df, rain, crop, irr = load()

# ─────────────────────────────────────────────
# SIDEBAR – FILTERS
# ─────────────────────────────────────────────
st.sidebar.markdown(
    """
    <div style="background:#27a6dc;border-radius:8px;padding:10px 14px;text-align:center;margin-bottom:4px">
        <span style="color:#0a1929;font-size:1.15rem;font-weight:800;letter-spacing:1px">💧 WaterCrisis AI</span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")
st.sidebar.header("🔍 Filters")

states   = ["All"] + sorted(df["state"].unique())
sel_state= st.sidebar.selectbox("State", states)
crops    = ["All"] + sorted(df["crop_type"].unique())
sel_crop = st.sidebar.selectbox("Crop", crops)
seasons  = ["All"] + sorted(df["season"].unique())
sel_season=st.sidebar.selectbox("Season", seasons)

fdf = df.copy()
if sel_state  != "All": fdf = fdf[fdf["state"]    == sel_state]
if sel_crop   != "All": fdf = fdf[fdf["crop_type"] == sel_crop]
if sel_season != "All": fdf = fdf[fdf["season"]   == sel_season]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Records shown:** {len(fdf):,}")
st.sidebar.markdown("---")
st.sidebar.markdown("### 📚 About\nB.Tech AIML Mini Project\nSphoorthy Engineering College\nAY 2025–26")

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
st.markdown("# 💧 Water Crisis & Irrigation Inefficiency Analysis")
st.markdown("#### AI-Powered Analytics Dashboard — *Sphoorthy Engineering College, Dept. CSE (AIML)*")
st.markdown("---")

# ── KPI Row ────────────────────────────────────
c1,c2,c3,c4,c5,c6 = st.columns(6)
kpi_style = "background:#112236;border:1px solid rgba(39,166,220,.25);border-radius:10px;padding:14px;text-align:center"
for col, icon, val, label in [
    (c1,"💧", f"{fdf['water_requirement_mm'].mean():.1f} mm","Avg Water Req"),
    (c2,"⚡", f"{fdf['irrigation_efficiency_pct'].mean():.1f} %","Avg Efficiency"),
    (c3,"🔴", f"{(fdf['water_stress_level'].isin(['High','Extreme'])).mean()*100:.1f} %","High Stress"),
    (c4,"🌡️", f"{fdf['et0_mm_day'].mean():.2f} mm/d","Mean ET₀"),
    (c5,"🕳️", f"{fdf['groundwater_level_m'].mean():.1f} m","Avg GW Depth"),
    (c6,"📦", f"{len(fdf):,}","Records"),
]:
    col.markdown(f"""<div style="{kpi_style}"><div style="font-size:1.5rem">{icon}</div>
    <div style="font-size:1.6rem;font-weight:800;color:#27a6dc">{val}</div>
    <div style="font-size:.78rem;color:#7ba8c4">{label}</div></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 1: Monthly trend + Stress pie ─────────────────
r1c1, r1c2 = st.columns([2,1])

with r1c1:
    st.subheader("📈 Monthly Water Requirement Trend")
    monthly = fdf.groupby("month")["water_requirement_mm"].mean().reset_index()
    monthly["month_name"] = monthly["month"].map({1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"})
    rain_monthly = rain.groupby("month")["actual_rainfall_mm"].mean().reset_index()
    fig = make_subplots(specs=[[{"secondary_y":True}]])
    fig.add_trace(go.Bar(x=monthly["month_name"], y=monthly["water_requirement_mm"],
                         name="Water Req (mm)", marker_color="#27a6dc", opacity=0.75), secondary_y=False)
    fig.add_trace(go.Scatter(x=monthly["month_name"], y=rain_monthly["actual_rainfall_mm"],
                              name="Rainfall (mm)", line=dict(color="#0fbf8a",width=2.5), mode="lines+markers"), secondary_y=True)
    fig.update_layout(paper_bgcolor="#112236", plot_bgcolor="#112236",
                      font_color="#7ba8c4", legend=dict(bgcolor="rgba(0,0,0,0)"), height=300)
    st.plotly_chart(fig, use_container_width=True)

with r1c2:
    st.subheader("🟢 Water Stress Levels")
    vc = fdf["water_stress_level"].value_counts().reset_index()
    vc.columns = ["Level","Count"]
    fig2 = px.pie(vc, values="Count", names="Level",
                  color="Level",
                  color_discrete_map={"Low":"#27d174","Moderate":"#f0c929","High":"#f07d29","Extreme":"#e03b24"},
                  hole=0.45)
    fig2.update_layout(paper_bgcolor="#112236", font_color="#7ba8c4", height=300,
                       legend=dict(bgcolor="rgba(0,0,0,0)"))
    st.plotly_chart(fig2, use_container_width=True)

# ── Row 2: Crop demand + Efficiency ──────────────────────
r2c1, r2c2 = st.columns(2)

with r2c1:
    st.subheader("🌾 Crop-wise Water Demand")
    crop_grp = fdf.groupby("crop_type")["water_requirement_mm"].mean().sort_values(ascending=True).reset_index()
    fig3 = px.bar(crop_grp, x="water_requirement_mm", y="crop_type", orientation="h",
                  color="water_requirement_mm", color_continuous_scale="Blues",
                  labels={"water_requirement_mm":"Avg Water Req (mm)","crop_type":"Crop"})
    fig3.update_layout(paper_bgcolor="#112236", plot_bgcolor="#112236", font_color="#7ba8c4",
                       coloraxis_showscale=False, height=300)
    st.plotly_chart(fig3, use_container_width=True)

with r2c2:
    st.subheader("⚙️ Irrigation Efficiency by Method")
    eff = fdf.groupby("irrigation_method")["irrigation_efficiency_pct"].mean().sort_values(ascending=False).reset_index()
    colors = ["#27d174" if v>=80 else "#f0c929" if v>=65 else "#e03b24" for v in eff["irrigation_efficiency_pct"]]
    fig4 = px.bar(eff, x="irrigation_method", y="irrigation_efficiency_pct",
                  color="irrigation_efficiency_pct",
                  color_continuous_scale=["#e03b24","#f0c929","#27d174"],
                  range_color=[30,100],
                  labels={"irrigation_method":"Method","irrigation_efficiency_pct":"Efficiency (%)"})
    fig4.update_layout(paper_bgcolor="#112236", plot_bgcolor="#112236", font_color="#7ba8c4",
                       coloraxis_showscale=False, height=300)
    fig4.add_hline(y=70, line_dash="dash", line_color="gray", annotation_text="70% target")
    st.plotly_chart(fig4, use_container_width=True)

# ── Row 3: Scatter + State bar ──────────────────────────
r3c1, r3c2 = st.columns(2)

with r3c1:
    st.subheader("🔵 Rainfall vs Water Requirement")
    fig5 = px.scatter(fdf, x="rainfall_mm", y="water_requirement_mm",
                      color="water_stress_level",
                      color_discrete_map={"Low":"#27d174","Moderate":"#f0c929","High":"#f07d29","Extreme":"#e03b24"},
                      opacity=0.55, size_max=8,
                      labels={"rainfall_mm":"Rainfall (mm)","water_requirement_mm":"Water Req (mm)"})
    fig5.update_layout(paper_bgcolor="#112236", plot_bgcolor="#112236",
                       font_color="#7ba8c4", height=300)
    st.plotly_chart(fig5, use_container_width=True)

with r3c2:
    st.subheader("🗺️ State-wise Water Requirement")
    state_grp = fdf.groupby("state")["water_requirement_mm"].mean().sort_values(ascending=False).reset_index()
    fig6 = px.bar(state_grp, x="state", y="water_requirement_mm",
                  color="water_requirement_mm", color_continuous_scale="RdYlBu_r",
                  labels={"state":"State","water_requirement_mm":"Avg Water Req (mm)"})
    fig6.update_layout(paper_bgcolor="#112236", plot_bgcolor="#112236",
                       font_color="#7ba8c4", coloraxis_showscale=False,
                       xaxis_tickangle=-35, height=300)
    st.plotly_chart(fig6, use_container_width=True)

# ── Row 4: Correlation heatmap + GW trend ──────────────
r4c1, r4c2 = st.columns(2)

with r4c1:
    st.subheader("🔥 Feature Correlation Heatmap")
    num_cols = ["temp_mean_c","humidity_pct","rainfall_mm","et0_mm_day",
                "soil_moisture_pct","vpd_kpa","water_requirement_mm",
                "irrigation_efficiency_pct","groundwater_level_m","stress_encoded"]
    corr = fdf[num_cols].corr().round(2)
    fig7 = px.imshow(corr, text_auto=True, aspect="auto",
                     color_continuous_scale="RdBu", zmin=-1, zmax=1)
    fig7.update_layout(paper_bgcolor="#112236", font_color="#7ba8c4",
                       coloraxis_showscale=False, height=350)
    st.plotly_chart(fig7, use_container_width=True)

with r4c2:
    st.subheader("📉 Groundwater Depth Trend")
    gw_trend = df.groupby("year")["groundwater_level_m"].mean().reset_index()
    fig8 = px.line(gw_trend, x="year", y="groundwater_level_m",
                   markers=True, line_shape="spline",
                   labels={"year":"Year","groundwater_level_m":"Depth Below Ground (m)"})
    fig8.update_traces(line_color="#e03b24", marker_size=7)
    fig8.update_layout(paper_bgcolor="#112236", plot_bgcolor="#112236",
                       font_color="#7ba8c4", height=350)
    fig8.add_annotation(xref="paper",yref="paper",x=0.98,y=0.05,
        text="⚠️ Declining trend indicates over-extraction",
        showarrow=False, font=dict(size=10,color="#f07d29"),
        bgcolor="#1a2e44", bordercolor="#f07d29", borderwidth=1)
    st.plotly_chart(fig8, use_container_width=True)

# ── Interactive Prediction ──────────────────────────────
st.markdown("---")
st.subheader("🤖 Quick Prediction")
pc1, pc2, pc3, pc4 = st.columns(4)
crop_sel = pc1.selectbox("Crop",["Rice","Wheat","Cotton","Sugarcane","Maize","Soybean","Pulses","Vegetables"])
method_sel = pc2.selectbox("Method",["Flood","Drip","Sprinkler","Furrow","Sub-Surface Drip"])
temp_sel = pc3.slider("Mean Temp (°C)", 15.0, 45.0, 28.5, 0.5)
rain_sel = pc4.slider("Rainfall (mm)", 0, 200, 10)

if st.button("🔮 Predict", type="primary"):
    try:
        reg = joblib.load(os.path.join(MODELS,"rf_regressor.pkl"))
        cls = joblib.load(os.path.join(MODELS,"rf_classifier.pkl"))
        pre = joblib.load(os.path.join(MODELS,"preprocessor.pkl"))
        lmp = joblib.load(os.path.join(MODELS,"label_map.pkl"))

        X = pd.DataFrame([{
            "temp_max_c":temp_sel+6,"temp_min_c":temp_sel-6,"temp_mean_c":temp_sel,
            "humidity_pct":65,"wind_speed_kmh":12,"solar_radiation_mj":18,
            "sunshine_hours":8,"rainfall_mm":rain_sel,"soil_moisture_pct":28,
            "vpd_kpa":1.2,"et0_mm_day":5.5,"groundwater_level_m":15,
            "field_area_ha":5,"growth_stage":2,"irrigation_efficiency_pct":65,
            "heat_index":temp_sel+65*0.55+18*0.1,
            "aridity_index":rain_sel/(5.5*30+1),
            "month_sin":np.sin(2*np.pi*6/12),"month_cos":np.cos(2*np.pi*6/12),
            "crop_type":crop_sel,"soil_type":"Alluvial",
            "irrigation_method":method_sel,"season":"Kharif",
        }])
        feats = ["temp_max_c","temp_min_c","temp_mean_c","humidity_pct","wind_speed_kmh",
                 "solar_radiation_mj","sunshine_hours","rainfall_mm","soil_moisture_pct",
                 "vpd_kpa","et0_mm_day","groundwater_level_m","field_area_ha","growth_stage",
                 "irrigation_efficiency_pct","heat_index","aridity_index","month_sin","month_cos",
                 "crop_type","soil_type","irrigation_method","season"]
        Xt = pre.transform(X[feats])
        wr  = max(0, reg.predict(Xt)[0])
        sl  = lmp.get(cls.predict(Xt)[0],"Moderate")
        color = {"Low":"green","Moderate":"orange","High":"red","Extreme":"red"}[sl]
        st.success(f"💧 **Water Requirement:** {wr:.1f} mm  |  🏷️ **Stress Level:** {sl}")
    except Exception as e:
        wapprox = max(0, temp_sel * 1.8 - rain_sel * 0.6 + 20)
        sl = "High" if wapprox > 150 else "Moderate" if wapprox > 60 else "Low"
        st.info(f"💧 **Estimated Water Requirement:** {wapprox:.1f} mm  |  📊 **Stress:** {sl}")
        st.caption(f"*(Demo mode – run train.py for live prediction)*")

# ── Saved Plots ─────────────────────────────────────────
st.markdown("---")
st.subheader("📸 ML Training Plots")

plot_files = {
    "Bar: Water by Crop":     "bar_water_by_crop.png",
    "Line: Monthly ET₀":      "line_monthly_et0.png",
    "Pie: Stress Dist":       "pie_stress_distribution.png",
    "Scatter: Rain vs Req":   "scatter_rain_vs_req.png",
    "Heatmap: Correlation":   "heatmap_correlation.png",
    "Reg: Actual vs Pred":    "reg_actual_vs_pred.png",
    "Cls: Confusion Matrix":  "cls_confusion_matrix.png",
}

# Collect only plots that actually exist on disk
available = {name: os.path.join(PLOTS, fname)
             for name, fname in plot_files.items()
             if os.path.exists(os.path.join(PLOTS, fname))}

if not available:
    st.info("📂 No training plots found. Run `python train.py` first to generate them.")
else:
    items = list(available.items())
    # Render in rows of 3
    for row_start in range(0, len(items), 3):
        row_items = items[row_start : row_start + 3]
        cols = st.columns(len(row_items))
        for col, (name, path) in zip(cols, row_items):
            col.image(path, caption=name, use_container_width=True)

st.markdown("---")
st.markdown("*💧 Water Crisis AI · Sphoorthy Engineering College · AIML Mini Project 2025–26*")