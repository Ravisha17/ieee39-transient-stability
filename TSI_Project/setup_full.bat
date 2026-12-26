@echo off
REM ---------------------------------------------------------------------------
REM  FULL setup: everything in setup_ui.bat PLUS the packages needed to retrain
REM  the model (optuna, shap, matplotlib, torch CPU ...) and run all tests.
REM  Needs Python 3.12 (64-bit) and an internet connection once (~1.5 GB download).
REM  Only the UI?  Use setup_ui.bat instead (smaller, faster).
REM ---------------------------------------------------------------------------
title Full setup - IEEE 39-Bus Stability Predictor
cd /d "%~dp0"

set "PY="
py -3.12 -c "import sys" >nul 2>&1 && set "PY=py -3.12"
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo [ERROR] Python 3.12 was not found.
    echo         Install it from https://www.python.org/downloads/release/python-3124/
    echo         ^(Windows installer 64-bit, tick "Add python.exe to PATH"^), then run this file again.
    pause
    exit /b 1
)

echo Using: %PY%
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment .venv ...
    %PY% -m venv .venv || goto :fail
)
echo Installing packages - this takes several minutes the first time ...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -r "requirements.txt" || goto :fail
echo Installing torch (CPU build, needed only for retraining the mlp family) ...
".venv\Scripts\python.exe" -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu || goto :fail

echo.
echo  Checking the installation with the test suite ...
pushd ml_tsi
"..\.venv\Scripts\python.exe" -m pytest tests -q
popd

echo.
echo  Setup finished.  start_ui.bat opens the app;  see the main README.md for retraining.
echo.
pause
exit /b 0

:fail
echo.
echo [ERROR] Setup failed - see the messages above (is the internet connection working?).
pause
exit /b 1
