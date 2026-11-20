@echo off
rem One-click launcher: installs on first run, then starts the app.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python install.py || (pause & exit /b 1)
)
.venv\Scripts\python.exe main.py %*
if errorlevel 1 pause
