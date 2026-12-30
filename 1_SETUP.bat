@echo off
cd /d "%~dp0"
title Setup
if exist .venv\Scripts\python.exe goto install
echo Creating the Python environment...
py -3.12 -m venv .venv
if not exist .venv\Scripts\python.exe py -3.11 -m venv .venv
if not exist .venv\Scripts\python.exe goto nopython
:install
echo Installing. This can take several minutes the first time...
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo.
echo DONE. Now double-click 2_START_APP.bat
pause
exit /b 0
:nopython
echo.
echo Python 3.12 was not found. Install it from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH". Then run this file again.
pause
exit /b 1
:failed
echo.
echo Something failed. Take a photo of this window and send it to Claude.
pause
exit /b 1
