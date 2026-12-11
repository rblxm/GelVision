#!/bin/bash
cd "$(dirname "$0")"

# 1. Kill any existing Streamlit instance on port 8501 to prevent stale code executions
lsof -ti :8501 | xargs kill -9 2>/dev/null || true

# 2. Create the virtual environment on first run
if [ ! -f "venv/bin/python" ]; then
    if ! command -v python3 &> /dev/null; then
        echo "Error: Python 3 not found. Install it from https://www.python.org/downloads/"
        read -p "Press [Enter] to exit..."
        exit 1
    fi
    python3 -m venv venv || { echo "Error: could not create venv."; read -p "Press [Enter] to exit..."; exit 1; }
fi
PYTHON_BIN="venv/bin/python"

# 3. Install or update dependencies
$PYTHON_BIN -m pip install -q -r requirements.txt || { echo "Error: dependency install failed."; read -p "Press [Enter] to exit..."; exit 1; }

# 4. Launch Streamlit through python -m (immune to broken shebangs in venv/bin/streamlit)
$PYTHON_BIN -m streamlit run gelvision/app.py --browser.gatherUsageStats=false --server.runOnSave=true

if [ $? -ne 0 ]; then
    echo ""
    read -p "Press [Enter] to exit..."
fi
