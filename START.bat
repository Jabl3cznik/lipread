@echo off
rem Double-click this file to start Lipread (after running INSTALL.bat once).
cd /d "%~dp0"
.venv\Scripts\python.exe -m lipread %*
pause
