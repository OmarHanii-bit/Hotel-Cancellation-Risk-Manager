@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=%USERPROFILE%\.venvs\hotel-cancellation-risk-manager\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo The project virtual environment was not found.
    echo Create it and install the dependencies first:
    echo     python -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    exit /b 1
)

"%PYTHON%" -m streamlit run app.py
