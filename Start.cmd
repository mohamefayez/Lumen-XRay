@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH="
if exist "runtime\python.exe" (
    set "PYTHONNOUSERSITE=1"
    set "MPLCONFIGDIR=%CD%\runtime\mplcache"
    "runtime\python.exe" xray.py %*
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" xray.py %*
) else (
    python xray.py %*
)
if errorlevel 1 pause
