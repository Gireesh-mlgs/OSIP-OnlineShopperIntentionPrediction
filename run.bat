@echo off
title OSPI - Local Machine Learning Engine
echo ========================================================
echo   Launching OSPI - Local Purchase Intelligence CLI
echo ========================================================
echo.

cd /d "%~dp0"
py -3 -m src.cli

if %ERRORLEVEL% neq 0 (
    echo.
    echo If Python is not on your PATH, install Python 3.11+ or run via PowerShell.
    pause
)
