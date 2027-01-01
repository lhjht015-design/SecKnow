@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0scripts\stop.ps1" -Portable -KeepInfrastructure
if errorlevel 1 pause
