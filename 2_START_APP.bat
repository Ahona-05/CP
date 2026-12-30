@echo off
cd /d "%~dp0"
title Speaker Identification
if not exist .venv\Scripts\python.exe goto nosetup
echo Starting... please wait. Keep this window open.
.venv\Scripts\python.exe app.py
if errorlevel 1 goto failed
exit /b 0
:nosetup
echo Please double-click 1_SETUP.bat first.
pause
exit /b 1
:failed
echo.
echo The app stopped with a problem. Take a photo of this window and send it to Claude.
pause
exit /b 1
