@echo off
start "" "%~dp0app\.venv\Scripts\pythonw.exe" "%~dp0app\local_server.py" --dry-run %*
exit /b 0
