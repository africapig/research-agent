@echo off
rem Chat without an API key (rule-based stand-in model, for testing the plumbing).
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\research-agent\Scripts\python.exe"
set PYTHONUTF8=1
if not exist "%PY%" (echo Run setup.bat first. & pause & exit /b 1)
"%PY%" main.py --verbose --offline %*
pause
