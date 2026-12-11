@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup_windows.bat first.
    pause
    exit /b 1
)
set KERAS_BACKEND=tensorflow
.venv\Scripts\python.exe aircanvas.py %*
if errorlevel 1 pause
