#!/bin/bash
cd "$(dirname "$0")"

fail() {
    echo ""
    echo "Error: $1"
    read -p "Press [Enter] to exit..."
    exit 1
}

echo "GelVision launcher"
echo "Folder: $(pwd)"
echo ""

# 1. Kill any existing Streamlit instance on port 8501 to prevent stale code executions
lsof -ti :8501 | xargs kill -9 2>/dev/null || true

# 2. Check for Python 3.10 or newer
if ! command -v python3 &> /dev/null; then
    fail "Python 3 not found. Install Python 3.10 or newer from https://www.python.org/downloads/"
fi
if ! python3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"; then
    fail "Python 3.10 or newer is required. Found $(python3 --version). Install a newer version from https://www.python.org/downloads/"
fi

# 3. Create the virtual environment on first run
if [ ! -f "venv/bin/python" ]; then
    echo "Creating virtual environment (first run only)..."
    python3 -m venv venv || fail "could not create the virtual environment."
fi
PYTHON_BIN="venv/bin/python"

# 4. Install or update dependencies (first run downloads about 150 MB and takes a few minutes)
echo "Installing dependencies. The first run takes a few minutes; progress is shown below."
$PYTHON_BIN -m pip install -r requirements.txt || fail "dependency install failed. See the messages above."

# 5. Open the browser once the server is up
echo ""
echo "Starting GelVision at http://localhost:8501 (keep this window open while you use the app)."
(sleep 5 && open "http://localhost:8501") &

# 6. Launch Streamlit through python -m (immune to broken shebangs in venv/bin/streamlit)
$PYTHON_BIN -m streamlit run gelvision/app.py --server.port=8501 --server.headless=true --browser.gatherUsageStats=false --server.runOnSave=true

if [ $? -ne 0 ]; then
    echo ""
    read -p "Press [Enter] to exit..."
fi
