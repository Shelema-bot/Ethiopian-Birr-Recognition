@echo off
REM =========================================================
REM  Ethiopian Birr Recognition System  —  Launcher
REM  Usage: run   (or .\run in PowerShell)
REM =========================================================

cd /d "%~dp0"

REM Check the virtual environment exists
if not exist "venv\Scripts\python.exe" (
    echo.
    echo  ERROR: Virtual environment not found.
    echo  Expected: %~dp0venv\Scripts\python.exe
    echo.
    echo  Create it with:
    echo    python -m venv venv
    echo    venv\Scripts\pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

REM Check key dependencies
venv\Scripts\python.exe -c "import PySide6, tensorflow, ultralytics, PIL" 2>nul
if errorlevel 1 (
    echo.
    echo  ERROR: One or more required packages are missing.
    echo  Install with:  venv\Scripts\pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

REM Check the trained model exists
venv\Scripts\python.exe -c "import pathlib; p=pathlib.Path('runs/detect/models/yolo_birr/weights/best.pt'); exit(0 if p.exists() else 1)" 2>nul
if errorlevel 1 (
    echo.
    echo  WARNING: YOLO detection model not found.
    echo  Single-note recognition will still work.
    echo  For multi-note detection, run:
    echo    venv\Scripts\python.exe src\train_yolo.py
    echo.
)

echo  Starting Ethiopian Birr Recognition System...
venv\Scripts\python.exe desktop_app.py
if errorlevel 1 (
    echo.
    echo  Application exited with an error. See above for details.
    pause
)
