@echo off
REM ---------------------------------------------------------------------------
REM  Starts the stability UI AND the PSS/E plot watcher.
REM  Every prediction shown in the UI is re-simulated in PSS/E and its rotor angle
REM  + speed deviation plots are saved to psse_trajectories\output\<scenario>\
REM  (not opened; add --open to open summary.png each time). Close both windows to stop.
REM ---------------------------------------------------------------------------
title PSS/E plot watcher (close to stop)
cd /d "%~dp0"
set "TSI_PSSE_QUEUE=%~dp0queue"

if not exist "..\.venv\Scripts\python.exe" (
    echo [ERROR] ..\.venv not found - run setup_full.bat or setup_ui.bat in the project folder first.
    pause
    exit /b 1
)

REM The UI window inherits TSI_PSSE_QUEUE, so it drops one JSON per prediction into .\queue
start "IEEE 39-Bus Stability Predictor" cmd /c ""..\start_ui.bat""

"..\.venv\Scripts\python.exe" watch_ui.py %*
pause
