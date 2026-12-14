@echo off
rem Scripted demo for the video. Press Enter between steps.
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\research-agent\Scripts\python.exe"
set PYTHONUTF8=1
if not exist "%PY%" (echo Run setup.bat first. & pause & exit /b 1)
"%PY%" scripts\demo.py --pause %*
pause
