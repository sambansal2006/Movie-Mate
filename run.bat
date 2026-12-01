@echo off
title MovieMate - AI Recommendation Web App
cd /d "%~dp0"
echo ====================================================
echo Starting MovieMate Web Application...
echo ====================================================
".venv\Scripts\python.exe" app.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo An error occurred while starting MovieMate.
    pause
)
