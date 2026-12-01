@echo off
REM EVRoute - double-click to start. First run sets everything up (2-3 min), later runs start in seconds.
cd /d "%~dp0"
REM Already running? Just open the browser instead of starting a second copy.
netstat -ano | findstr /R /C:"127.0.0.1:8000 .*LISTENING" >nul && (start "" http://127.0.0.1:8000 & exit /b)
if not exist ".venv\Scripts\python.exe" (
  echo Setting up EVRoute for the first time...
  py -3.11 -m venv .venv || python -m venv .venv
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
start "" http://127.0.0.1:8000
".venv\Scripts\python.exe" -m evroute serve
pause
