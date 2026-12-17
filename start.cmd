@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe module\app.py
) else (
  python module\app.py
)
if errorlevel 1 pause
