# Run vaila with the venv Python (no `uv run`, so the environment is never re-synced)
Set-Location $PSScriptRoot
$env:UV_NO_SYNC = "1"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $python) {
    & $python (Join-Path $PSScriptRoot "vaila.py") @args
} else {
    Write-Host ".venv not found; run pwsh bin/setup_pyproject.ps1 first." -ForegroundColor Red
}
# Keep terminal open after execution
Write-Host ""
Write-Host "Program finished. Press Enter to close this window..." -ForegroundColor Yellow
Read-Host
