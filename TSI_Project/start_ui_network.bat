@echo off
REM ---------------------------------------------------------------------------
REM  Same as start_ui.bat, but other computers/phones on the SAME Wi-Fi / LAN
REM  can also open the app. The address to share is printed below once it starts.
REM  Only use this on a network you trust (home, lab, venue) - there is no login.
REM ---------------------------------------------------------------------------
title IEEE 39-Bus Stability Predictor - shared on local network (close to stop)
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] .venv not found - first-time use: double-click setup_ui.bat
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"

echo.
echo  Starting the predictor for the local network ...
echo  Loading the model takes about 20 seconds.
python "ml_tsi\ui\app.py" --host 0.0.0.0 --port 8000 --open
if errorlevel 1 (
    echo.
    echo [ERROR] The server stopped with an error - see the message above.
)
pause
