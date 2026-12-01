# Lipread installer for Windows. Run by double-clicking INSTALL.bat.
# Safe to run again: steps that are already done are skipped.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Refresh-Path {
  $env:Path = [Environment]::GetEnvironmentVariable("Path","Machine") + ";" +
              [Environment]::GetEnvironmentVariable("Path","User") + ";" +
              "$env:USERPROFILE\.local\bin;$env:LOCALAPPDATA\Programs\Ollama"
}

Step "1/5 Installing uv (Python manager) and Ollama (text cleanup AI)"
Refresh-Path
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  winget install -e --id astral-sh.uv --accept-source-agreements --accept-package-agreements
}
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
  winget install -e --id Ollama.Ollama --accept-source-agreements --accept-package-agreements
}
Refresh-Path
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Write-Host "uv could not be installed. Install 'App Installer' from the Microsoft Store, then run INSTALL.bat again." -ForegroundColor Red
  Read-Host "Press Enter to close"; exit 1
}

Step "2/5 Creating the Python environment and installing packages (a few GB, takes a while)"
if (-not (Test-Path ".venv\Scripts\python.exe")) { uv venv --python 3.12 .venv }
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if ($LASTEXITCODE -ne 0) {
  Write-Host "Package install failed. Copy the red text above and send it for help." -ForegroundColor Red
  Read-Host "Press Enter to close"; exit 1
}

Step "3/5 Downloading the lip-reading model (~1.2 GB)"
.venv\Scripts\python.exe download_models.py
if ($LASTEXITCODE -ne 0) { Read-Host "Download failed. Press Enter to close"; exit 1 }

Step "4/5 Downloading the text cleanup AI (~2.5 GB, optional)"
if (Get-Command ollama -ErrorAction SilentlyContinue) {
  try { Invoke-WebRequest http://localhost:11434 -UseBasicParsing | Out-Null }
  catch { Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden; Start-Sleep 5 }
  ollama pull qwen3:4b
} else {
  Write-Host "Ollama not found - Lipread will type the raw lip-reading text instead." -ForegroundColor Yellow
}

Step "5/5 Creating the 'Start Lipread' shortcut on your Desktop"
$desktop = [Environment]::GetFolderPath("Desktop")
@"
@echo off
cd /d "$Root"
.venv\Scripts\python.exe lipread_app.py %*
pause
"@ | Set-Content -Encoding ASCII "$desktop\Start Lipread.bat"

Write-Host "`nDone! Double-click 'Start Lipread' on your Desktop." -ForegroundColor Green
Read-Host "Press Enter to close"
