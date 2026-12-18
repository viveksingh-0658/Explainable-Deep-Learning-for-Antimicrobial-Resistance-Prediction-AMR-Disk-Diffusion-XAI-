@echo off
setlocal
cd /d "%~dp0"
set "MPLCONFIGDIR=%~dp0.mplconfig"
if not exist "%MPLCONFIGDIR%" mkdir "%MPLCONFIGDIR%"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import streamlit" >nul 2>nul
    if %errorlevel%==0 (
        ".venv\Scripts\python.exe" -m streamlit run app.py %*
        exit /b %errorlevel%
    )
)

set "PY_CMD="
python -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>nul
if %errorlevel%==0 set "PY_CMD=python"

if "%PY_CMD%"=="" (
    py -3 -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>nul
    if %errorlevel%==0 set "PY_CMD=py -3"
)

if "%PY_CMD%"=="" (
    echo Error: Python 3.10+ was not found. Install Python from python.org and re-run run_app.bat.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment ^(.venv^) and installing dependencies...
    %PY_CMD% -m venv .venv
    if %errorlevel% neq 0 (
        echo Failed to create virtual environment.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\pip.exe" install -r requirements.txt
    if %errorlevel% neq 0 (
        echo Failed to install dependencies from requirements.txt.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -m streamlit run app.py %*
