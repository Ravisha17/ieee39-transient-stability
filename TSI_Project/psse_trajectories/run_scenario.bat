@echo off
REM  One scenario by hand, e.g.:   run_scenario.bat --load 110 --dispatch D3 --loc LINE_3_4_1 --open
REM  or from a UI export:          run_scenario.bat --json "%USERPROFILE%\Downloads\stability_110pct_D3_LINE_3_4_1.json" --open
cd /d "%~dp0"
"..\.venv\Scripts\python.exe" run_scenario.py %*
