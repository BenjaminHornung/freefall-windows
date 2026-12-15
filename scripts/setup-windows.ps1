<#
.SYNOPSIS
    Sets up Freefall Brain (Python) and the native Rust Windows client on Windows 11/10.
#>
[CmdletBinding()]
param(
    [switch]$SkipRust,
    [switch]$RunTests
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

Write-Host "==> Freefall Windows Setup ($RepoRoot)" -ForegroundColor Cyan

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv package manager..."
    irm https://astral.sh/uv/install.ps1 | iex
    $env:PATH = "$env:USERPROFILE\.local\bin;$env:PATH"
}

Write-Host "==> Creating Python 3.12 virtualenv for brain/ ..." -ForegroundColor Cyan
Push-Location (Join-Path $RepoRoot "brain")
try {
    uv python install 3.12 | Out-Null
    uv venv --python 3.12
    if ($RunTests) {
        uv pip install -e ".[dev]"
        .\.venv\Scripts\pytest.exe -q
    } else {
        uv pip install -e .
    }
    Write-Host "==> Running freefall doctor ..." -ForegroundColor Cyan
    .\.venv\Scripts\freefall.exe doctor
} finally {
    Pop-Location
}

if (-not $SkipRust) {
    if (Get-Command cargo -ErrorAction SilentlyContinue) {
        Write-Host "==> Building native Rust Windows binaries (app-win) ..." -ForegroundColor Cyan
        Push-Location (Join-Path $RepoRoot "app-win")
        try {
            if ($RunTests) {
                $env:FREEFALL_REQUIRE_BRAIN_INTEROP = "1"
                cargo test --workspace
            }
            cargo build --release
            Write-Host "Built binaries:" -ForegroundColor Green
            Write-Host "  app-win\target\release\freefall-client.exe"
            Write-Host "  app-win\target\release\freefall-win.exe"
        } finally {
            Pop-Location
        }
    } else {
        Write-Warning "Rust/Cargo not found. Install via https://rustup.rs/ with MSVC build tools to build freefall-win.exe."
    }
}

Write-Host "`nSetup complete! Launch the UI with: app-win\target\release\freefall-win.exe" -ForegroundColor Green
