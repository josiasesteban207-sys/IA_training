$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "No existe .venv. Sigue los pasos de instalación de README.md."
}

Set-Location $root
$env:PYTHONIOENCODING = "utf-8"

Write-Host "[1/2] Comprobando sintaxis..."
& $python -m compileall -q app.py core processing rules test train_facial_emotion.py
if ($LASTEXITCODE -ne 0) { throw "Falló compileall." }

Write-Host "[2/2] Ejecutando pruebas..."
& $python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Fallaron las pruebas." }

Write-Host "AI_TRAINER: validación completada."
