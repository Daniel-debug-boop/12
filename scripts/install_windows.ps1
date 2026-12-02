# install_windows.ps1 - best-effort Windows 11 installer for AIVoice.
#
# This script is NOT exercised in CI (no Windows runner). It mirrors the
# Linux install.sh flow as closely as possible and stops with a clear message
# on any missing prerequisite. Run it from the repository root in PowerShell:
#
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
#   .\scripts\install_windows.ps1
#
# Requires: Python 3.10-3.13 on PATH, network access for pip.

$ErrorActionPreference = "Stop"

function Fail($msg) { Write-Host "ERROR: $msg" -ForegroundColor Red; exit 1 }

# --- Python check ---------------------------------------------------------
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { Fail "python not found on PATH. Install Python 3.10-3.13 from python.org." }
$ver = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($ver -notmatch '^3\.(10|11|12|13)$') { Fail "Python $ver is not supported (need 3.10-3.13)." }

# --- venv -----------------------------------------------------------------
$venv = Join-Path $env:USERPROFILE ".aivoice-venv"
if (-not (Test-Path $venv)) {
    Write-Host "Creating venv at $venv"
    & python -m venv $venv
}
$python = Join-Path $venv "Scripts\python.exe"
$pip = Join-Path $venv "Scripts\pip.exe"

& $python -m pip install --upgrade pip

# --- dependencies ---------------------------------------------------------
if (Test-Path "requirements.txt") {
    & $pip install -r requirements.txt
} else {
    Fail "requirements.txt not found. Run from the repository root."
}
if (Test-Path "requirements-piper.txt") { & $pip install -r requirements-piper.txt }
& $pip install -e .

# --- models ---------------------------------------------------------------
Write-Host "Downloading models (this can take a few minutes)..."
& $python -m aivoice download

# --- launcher -------------------------------------------------------------
$binDir = Join-Path $venv "Scripts"
Write-Host ""
Write-Host "Install complete." -ForegroundColor Green
Write-Host "Activate with:  & `"$venv\Scripts\Activate.ps1`""
Write-Host "Then run:       aivoice doctor"
Write-Host "                aivoice run --profile fast_call"
Write-Host ""
Write-Host "For Discord, install VB-CABLE from https://vb-audio.com/Cable/ (admin) and see docs/WINDOWS.md."
