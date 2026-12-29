@echo off
setlocal
cls
echo ====================================================
echo   NotebookLM Digest Podcast - Launcher
echo ====================================================
echo.
echo   [1] Local   - Full Run (browser selector, no Docker)
echo   [2] Remote  - Full Run (tunnel + WhatsApp)
echo   [3] Local   - Fresh Run (ignore cached grouped topics)
echo   [4] Local   - Continue from last checkpoint
echo   [5] Remote  - Continue from last checkpoint
echo   [6] Local   - Dry Run
echo   [7] Remote  - Dry Run
echo   [0] Exit
echo.
choice /c 12345670 /n /m "Select an option (0-7): "
if errorlevel 8 goto done
if errorlevel 7 goto remote_dry
if errorlevel 6 goto local_dry
if errorlevel 5 goto remote_cont
if errorlevel 4 goto local_cont
if errorlevel 3 goto local_fresh
if errorlevel 2 goto remote_full
if errorlevel 1 goto local_full

:local_full
start "" "%~dp0app\.venv\Scripts\pythonw.exe" "%~dp0app\local_server.py" --user-profile local
goto done

:remote_full
start "" "%~dp0app\.venv\Scripts\pythonw.exe" "%~dp0app\local_server.py" --user-profile remote
goto done

:local_fresh
start "" "%~dp0app\.venv\Scripts\pythonw.exe" "%~dp0app\local_server.py" --user-profile local --fresh-topics
goto done

:local_cont
start "" "%~dp0app\.venv\Scripts\pythonw.exe" "%~dp0app\local_server.py" --user-profile local --continue
goto done

:remote_cont
start "" "%~dp0app\.venv\Scripts\pythonw.exe" "%~dp0app\local_server.py" --user-profile remote --continue
goto done

:local_dry
start "" "%~dp0app\.venv\Scripts\pythonw.exe" "%~dp0app\local_server.py" --user-profile local --dry-run
goto done

:remote_dry
start "" "%~dp0app\.venv\Scripts\pythonw.exe" "%~dp0app\local_server.py" --user-profile remote --dry-run
goto done

:done
exit /b 0
