@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run INSTALL.bat in this folder. Then open REVIEW.bat again.
  pause
  exit /b 1
)
call START.bat --review --skip-setup
