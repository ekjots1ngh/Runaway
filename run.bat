@echo off
REM ============================================================
REM  Runway - one-click launcher for Windows
REM  Double-click this file. First run sets everything up;
REM  after that it just starts the app.
REM ============================================================
cd /d "%~dp0"
title Runway

echo.
echo   ==========================================
echo    RUNWAY - cash-flow copilot on Xero
echo   ==========================================
echo.

REM --- find Python ---
where python >nul 2>nul
if errorlevel 1 (
  echo   [!] Python not found. Install it from https://python.org
  echo       and tick "Add Python to PATH" during setup, then rerun this.
  echo.
  pause
  exit /b
)

REM --- create venv on first run ---
if not exist "venv\Scripts\activate.bat" (
  echo   First run: setting up the environment. This takes a minute...
  python -m venv venv
  call venv\Scripts\activate.bat
  echo   Installing dependencies...
  python -m pip install --upgrade pip >nul
  pip install -r requirements.txt
) else (
  call venv\Scripts\activate.bat
)

echo.
echo   What do you want to run?
echo     [1] Full web app        (dashboard + autopilot at localhost:8000)
echo     [2] Agent in terminal   (proposals + policy gate)
echo     [3] Red-team tests      (16 attacks, for the judges)
echo     [4] Just open runway.html in the browser
echo.
set /p choice="   Enter 1, 2, 3 or 4:  "

if "%choice%"=="1" (
  set RUNWAY_MODE=mock
  echo.
  echo   Starting server... open  http://localhost:8000  in your browser.
  echo   Press Ctrl+C here to stop.
  echo.
  python -m uvicorn server:app --port 8000
) else if "%choice%"=="2" (
  echo.
  python runway_agent.py
  echo.
  pause
) else if "%choice%"=="3" (
  echo.
  python -m pytest test_gate.py -v
  echo.
  pause
) else if "%choice%"=="4" (
  start "" "runway.html"
) else (
  echo   No valid choice. Closing.
  timeout /t 2 >nul
)
