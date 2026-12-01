@echo off
REM Stops EVRoute if it is running (frees http://127.0.0.1:8000)
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /R /C:"127.0.0.1:8000 .*LISTENING"') do taskkill /PID %%p /F
echo EVRoute stopped.
timeout /t 2 >nul
