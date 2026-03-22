/* main.js – shared utilities for all pages */
const API = "http://localhost:8000";

// Check API health on every page load
async function checkApiStatus() {
  try {
    const r = await fetch(`${API}/health`, { signal: AbortSignal.timeout(2000) });
    if (r.ok) {
      document.getElementById("api-status").className = "status-dot online";
      document.getElementById("api-label").textContent = "API Online";
      return true;
    }
  } catch {}
  document.getElementById("api-status").className = "status-dot offline";
  document.getElementById("api-label").textContent = "API Offline";
  return false;
}

// Load KPIs on home page
async function loadKPIs() {
  try {
    const r = await fetch(`${API}/dashboard`);
    if (!r.ok) return;
    const d = await r.json();
    const k = d.kpis;
    document.getElementById("kpi-avg-req").textContent  = k.avg_water_req_mm + " mm";
    document.getElementById("kpi-efficiency").textContent = k.avg_irr_efficiency + " %";
    document.getElementById("kpi-stress").textContent   = k.pct_high_extreme_stress + " %";
    document.getElementById("kpi-et0").textContent      = k.avg_et0 + " mm/d";
    document.getElementById("kpi-gw").textContent       = k.avg_groundwater_m + " m";
  } catch (e) {
    console.log("KPI load failed:", e);
  }
}

window.addEventListener("DOMContentLoaded", () => {
  checkApiStatus();
  if (document.getElementById("kpi-grid")) loadKPIs();
});
