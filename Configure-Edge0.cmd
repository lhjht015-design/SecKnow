@echo off
setlocal
cd /d "%~dp0"
powershell.exe -STA -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0scripts\configure-edge.ps1"
if errorlevel 1 pause
