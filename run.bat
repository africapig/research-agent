@echo off
rem Double-click to chat with the agent (shows each step). Extra args are passed through.
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\research-agent\Scripts\python.exe"
set PYTHONUTF8=1
if not exist "%PY%" (echo Run setup.bat first. & pause & exit /b 1)
"%PY%" main.py --verbose %*
pause
