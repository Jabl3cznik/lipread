@echo off
rem Double-click this file to install Lipread.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_windows.ps1"
if errorlevel 1 (
  pause
  exit /b 1
)
