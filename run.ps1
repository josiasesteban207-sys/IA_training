$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "No existe .venv. Sigue los pasos de instalación de README.md."
}

Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
& $python app.py
