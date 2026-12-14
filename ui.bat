@echo off
rem Opens the web UI in your browser (http://localhost:8531). Close this window to stop it.
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\research-agent\Scripts\python.exe"
set PYTHONUTF8=1
if not exist "%PY%" (echo Run setup.bat first. & pause & exit /b 1)
"%PY%" -c "import streamlit" 2>nul || (echo Streamlit is not installed yet. Run setup.bat again. & pause & exit /b 1)
netstat -ano | findstr /r /c:":8531 .*LISTENING" >nul
if not errorlevel 1 (
  echo Port 8531 is already in use. The web UI is probably already running in another window.
  echo Opening it in your browser. If you see a different app, close that app's window and run ui.bat again.
  start http://localhost:8531
  pause
  exit /b 0
)
echo Starting the web UI... your browser will open http://localhost:8531 in a few seconds.
start "" cmd /c "timeout /t 6 /nobreak >nul & start http://localhost:8531"
"%PY%" -m streamlit run app.py --server.port 8531
pause
