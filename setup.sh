#!/bin/bash
# ══════════════════════════════════════════════════════
# Water Crisis AI – One-Click Setup & Run Script
# Usage: bash setup.sh
# ══════════════════════════════════════════════════════

set -e   # Exit on any error

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║   💧 Water Crisis AI – Setup & Launch           ║"
echo "║   Sphoorthy Engineering College | AIML 2025-26  ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

# ── Step 1: Check Python ──────────────────────────────
echo "[1/6] Checking Python version..."
python3 --version || { echo "ERROR: Python 3 not found!"; exit 1; }

# ── Step 2: Install dependencies ─────────────────────
echo "[2/6] Installing dependencies..."
pip install -r requirements.txt -q
echo "      ✓ Dependencies installed"

# ── Step 3: Generate datasets ────────────────────────
echo "[3/6] Generating datasets..."
python3 dataset/generate_dataset.py
echo "      ✓ Datasets created in dataset/"

# ── Step 4: Train ML models ───────────────────────────
echo "[4/6] Training ML models (this takes ~30 seconds)..."
python3 train.py
echo "      ✓ Models saved in ml_model/saved_models/"

# ── Step 5: Run tests ─────────────────────────────────
echo "[5/6] Running test suite..."
python3 -m pytest tests/test_all.py::TestDataset \
                  tests/test_all.py::TestMLModels \
                  tests/test_all.py::TestPerformance \
                  -v --tb=short -q 2>/dev/null && \
  echo "      ✓ Tests passed" || \
  echo "      ⚠ Some tests failed (install pytest to see details)"

# ── Step 6: Launch ────────────────────────────────────
echo "[6/6] Launching services..."
echo ""
echo "  Starting FastAPI backend on http://localhost:8000"
echo "  API Docs: http://localhost:8000/docs"
echo ""
echo "  To also run the dashboard: streamlit run dashboard.py"
echo "  To serve frontend: cd frontend && python3 -m http.server 3000"
echo ""
echo "  Press Ctrl+C to stop the API server"
echo ""

python3 -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
