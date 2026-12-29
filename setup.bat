@echo off
setlocal
echo ====================================================
echo   NotebookLM Digest Podcast - First-Time Setup
echo ====================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python is not installed or not on PATH.
  echo Install Python 3.11+ from https://www.python.org/downloads/ and re-run setup.bat.
  pause
  exit /b 1
)

python --version
echo.

if not exist "%~dp0app\.venv\Scripts\python.exe" (
  echo [1/4] Creating virtual environment at app\.venv ...
  python -m venv "%~dp0app\.venv"
  if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    pause
    exit /b 1
  )
) else (
  echo [1/4] Virtual environment app\.venv already exists.
)

echo [2/4] Installing Python dependencies ...
"%~dp0app\.venv\Scripts\pip.exe" install -r "%~dp0app\requirements.txt"
if errorlevel 1 (
  echo [ERROR] Failed to install Python dependencies.
  pause
  exit /b 1
)

echo [3/4] Installing Playwright Chromium browser ...
"%~dp0app\.venv\Scripts\playwright.exe" install chromium
if errorlevel 1 (
  echo [ERROR] Failed to install Playwright Chromium.
  pause
  exit /b 1
)

echo [4/4] Creating local config files from templates (if missing) ...
if not exist "%~dp0app\.env" (
  copy "%~dp0app\.env.example" "%~dp0app\.env" >nul
  echo   Created app\.env (edit this file to add your GEMINI_API_KEY)
) else (
  echo   app\.env already exists (kept unchanged)
)
if not exist "%~dp0app\notify_config.json" (
  copy "%~dp0app\notify_config.example.json" "%~dp0app\notify_config.json" >nul
  echo   Created app\notify_config.json (optional: only needed for WhatsApp mode)
) else (
  echo   app\notify_config.json already exists (kept unchanged)
)

echo.
echo ====================================================
echo   Setup Complete!
echo ====================================================
echo Next steps:
echo   1. Open app\.env and set GEMINI_API_KEY=your_key
echo   2. Run .\login.bat once to sign into NotebookLM
echo   3. Run .\main.bat (or .\run_from_clipboard.bat)
echo.
pause
exit /b 0
