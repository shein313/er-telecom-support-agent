@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe call setup_windows.bat
if not exist .venv\Scripts\python.exe exit /b 1
.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
pause
