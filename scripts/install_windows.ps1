# Lipread installer for Windows. Run it by double-clicking INSTALL.bat in the repository root.
# Safe to run again: steps that are already done are skipped.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Refresh-Path {
  $env:Path = [Environment]::GetEnvironmentVariable("Path","Machine") + ";" +
              [Environment]::GetEnvironmentVariable("Path","User") + ";" +
              "$env:USERPROFILE\.local\bin;$env:LOCALAPPDATA\Programs\Ollama"
}

Step "1/4 Installing uv (Python manager)"
Refresh-Path
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  winget install -e --id astral-sh.uv --accept-source-agreements --accept-package-agreements
}
Refresh-Path
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Write-Host "uv could not be installed. Install 'App Installer' from the Microsoft Store, then run INSTALL.bat again." -ForegroundColor Red
  Read-Host "Press Enter to close"; exit 1
}

Step "2/4 Creating the Python environment and installing packages (a few GB, takes a while)"
if (-not (Test-Path ".venv\Scripts\python.exe")) {
  uv venv --python 3.12 .venv
  if ($LASTEXITCODE -ne 0) { throw "Cannot create the Python 3.12 environment. Check uv and network access." }
}
.venv\Scripts\python.exe -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"
if ($LASTEXITCODE -ne 0) { throw "Move the existing .venv aside and run INSTALL.bat again for Python 3.12." }
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if ($LASTEXITCODE -ne 0) {
  Write-Host "Package install failed. Copy the red text above and send it for help." -ForegroundColor Red
  Read-Host "Press Enter to close"; exit 1
}

.venv\Scripts\python.exe -c "import cv2, mediapipe, torch, av; print(mediapipe.solutions.face_mesh.FaceMesh)"
if ($LASTEXITCODE -ne 0) { throw "Dependency check failed. Check the errors above and rerun INSTALL.bat." }

Step "3/4 Downloading the lip-reading model (~1.2 GB)"
.venv\Scripts\python.exe -m lipread.download
if ($LASTEXITCODE -ne 0) { Read-Host "Download failed. Press Enter to close"; exit 1 }

Step "4/4 Creating the 'Start Lipread' shortcut on your Desktop"
$desktop = [Environment]::GetFolderPath("Desktop")
@"
@echo off
cd /d "$Root"
.venv\Scripts\python.exe -m lipread %*
pause
"@ | Set-Content -Encoding ASCII "$desktop\Start Lipread.bat"

Write-Host "`nDone! Double-click 'Start Lipread' on your Desktop." -ForegroundColor Green
Read-Host "Press Enter to close"
