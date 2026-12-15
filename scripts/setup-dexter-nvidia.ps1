<#
.SYNOPSIS
    Sets up self-hosted Dexter-1-0.8B server for NVIDIA GPUs on Windows (Blackwell RTX PRO 500 6 GB, Ada, Ampere, Pascal).
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "bf16", "fp16", "fp32")]
    [string]$Dtype = "auto",
    [ValidateSet("none", "int8", "int8-dynamic", "fp8", "fp8-dynamic", "int4")]
    [string]$Quantize = "none",
    [string]$CudaIndex = "cu128",
    [switch]$SkipBench
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ServerDir = Join-Path $RepoRoot "dexter-server\server"

Write-Host "==> Setting up Dexter-1-0.8B server ($CudaIndex, dtype=$Dtype, quantize=$Quantize)..." -ForegroundColor Cyan
Write-Host "    Notes:"
Write-Host "      - RTX PRO 500 Blackwell (6 GB) / RTX 40xx / 30xx: use 'bf16' (~2.2 GB VRAM), or '-Quantize int8|fp8' (~1.5 GB VRAM) / '-Quantize int4' (~1.2 GB VRAM)"
Write-Host "      - GTX 1080 (Pascal 8 GB): use 'fp16' (and optionally '-Quantize int8'); pointer_head always stays FP32"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required. Run scripts\setup-windows.ps1 or install uv first."
}

Push-Location $ServerDir
try {
    uv python install 3.12 | Out-Null
    uv venv --python 3.12
    uv pip install --index-strategy unsafe-best-match `
        --extra-index-url "https://download.pytorch.org/whl/$CudaIndex" `
        torch torchvision
    uv pip install --index-strategy unsafe-best-match `
        --extra-index-url "https://download.pytorch.org/whl/$CudaIndex" `
        -e . pytest pytest-asyncio

    if (-not $SkipBench) {
        Write-Host "==> Running synthetic Dexter GPU benchmark ..." -ForegroundColor Cyan
        .\.venv\Scripts\dexter-server.exe bench --synthetic --device auto --dtype $Dtype --quantize $Quantize --runs 20 --warmup 5
    }
} finally {
    Pop-Location
}

Write-Host "`nStart Dexter server with:" -ForegroundColor Green
Write-Host "  dexter-server\server\.venv\Scripts\dexter-server.exe serve --host 127.0.0.1 --port 8770 --device cuda:0 --dtype $Dtype --quantize $Quantize"
