# install_vaila_command.ps1 - create the `vaila` command (vaila.cmd) on Windows
#
# Update Date: 23 December 2026
# Version: 0.4.19
#
# vaila.cmd runs the Python of this checkout's .venv directly (no `uv`), so it
# never re-syncs the environment and never swaps CUDA torch for the CPU wheels.
# Same launcher as the one written by install_vaila_win.ps1.
#
# Usage: pwsh bin/install_vaila_command.ps1

$ErrorActionPreference = 'Stop'
$vailaHome = Split-Path -Parent $PSScriptRoot
$python = Join-Path $vailaHome '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    Write-Error "$vailaHome\.venv not found; run pwsh bin/setup_pyproject.ps1 first."
}

@"
@echo off
set UV_NO_SYNC=1
"$python" "$vailaHome\vaila.py" %*
"@ | Out-File -FilePath (Join-Path $vailaHome 'vaila.cmd') -Encoding ASCII

$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (-not (($userPath -split ';') -contains $vailaHome)) {
    [Environment]::SetEnvironmentVariable('Path', ("$userPath".TrimEnd(';') + ';' + $vailaHome), 'User')
    Write-Host "Added $vailaHome to your user PATH (open a new terminal)." -ForegroundColor Green
}
Write-Host 'Created command: vaila' -ForegroundColor Green
