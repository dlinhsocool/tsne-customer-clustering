@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title TSNE Customer Clustering

if not exist "%~dp0run.ps1" (
    echo [ERROR] run.ps1 was not found beside run.bat.
    pause
    exit /b 2
)

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1"
set "RUN_EXIT_CODE=%ERRORLEVEL%"
if not "%RUN_EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Runner failed with exit code %RUN_EXIT_CODE%.
    pause
)
exit /b %RUN_EXIT_CODE%
