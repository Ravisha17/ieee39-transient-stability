@echo off
REM ---------------------------------------------------------------------------
REM  One-time setup for the IEEE 39-Bus Transient Stability Predictor UI.
REM  Needs Python 3.12 (64-bit) from python.org and an internet connection ONCE.
REM  Creates the .venv folder next to this file and installs the packages.
REM  Afterwards start the app with start_ui.bat (works offline).
REM ---------------------------------------------------------------------------
title Setup - IEEE 39-Bus Stability Predictor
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
echo Installing packages - this takes a few minutes the first time ...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -r "ml_tsi\ui\requirements_ui.txt" || goto :fail

echo.
echo  Setup finished.  Double-click start_ui.bat to open the app.
echo.
pause
exit /b 0

:fail
echo.
echo [ERROR] Setup failed - see the messages above (is the internet connection working?).
pause
exit /b 1
