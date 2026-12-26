@echo off
REM ---------------------------------------------------------------------------
REM  IEEE 39-Bus Transient Stability Predictor - one-click launcher
REM  Starts the FastAPI server on http://127.0.0.1:8000 and opens the browser
REM  as soon as the model is loaded (about 20 s). Close this window to stop.
REM ---------------------------------------------------------------------------
title IEEE 39-Bus Stability Predictor (close this window to stop)
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment .venv not found in "%~dp0".
    echo         First-time use: double-click setup_ui.bat ^(needs Python 3.12 + internet once^).
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"

echo.
echo  Starting the IEEE 39-Bus Transient Stability Predictor ...
echo  Loading the model takes about 20 seconds - the browser opens automatically.
echo  URL: http://127.0.0.1:8000
echo.
python "ml_tsi\ui\app.py" --open --port 8000
if errorlevel 1 (
    echo.
    echo [ERROR] The server stopped with an error - see the message above.
)
pause
