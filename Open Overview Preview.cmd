@echo off
setlocal
set "PYTHON=%TEMP%\nifty50-ml-runtime\venv\Scripts\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" "%~dp0research_desktop.py"
if errorlevel 1 pause
