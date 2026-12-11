@echo off
setlocal
cd /d "%~dp0"
echo Starting GelVision...

REM Activate local virtual environment if it exists
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
)

python -m pip install -r requirements.txt
python -m streamlit run gelvision/app.py --server.runOnSave=true
pause

