@echo off
REM Launch SwingTrack. The virtual environment lives outside OneDrive so it is not synced.
set VENV=%USERPROFILE%\venvs\apdp
if not exist "%VENV%\Scripts\python.exe" (
    echo Creating virtual environment in %VENV% ...
    python -m venv "%VENV%"
    "%VENV%\Scripts\python.exe" -m pip install --upgrade pip
    "%VENV%\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt"
)
cd /d "%~dp0"
"%VENV%\Scripts\python.exe" main.py
