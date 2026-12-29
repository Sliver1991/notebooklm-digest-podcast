@echo off
start "" "%~dp0app\.venv\Scripts\pythonw.exe" "%~dp0app\local_server.py" --continue %*
exit /b 0
