@echo off
setlocal
set KERAS_BACKEND=tensorflow
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 (
        python -m venv .venv
        if errorlevel 1 goto fail
    )
)
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip check
if errorlevel 1 goto fail
.venv\Scripts\python.exe self_test.py
if errorlevel 1 goto fail
echo Setup successful. Run run_aircanvas.bat to start.
pause
exit /b 0
:fail
echo Setup failed. Review the error above. Use a fresh .venv if necessary.
pause
exit /b 1
