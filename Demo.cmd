@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
    echo Drag a video onto Demo.cmd to preview it.
    pause
    exit /b
)
call Start.cmd "%~1"
