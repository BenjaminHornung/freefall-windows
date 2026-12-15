<#
.SYNOPSIS
    Sets up self-hosted Dexter-1-0.8B server for AMD Radeon RX 7900 XTX (ROCm on Windows).
.NOTES
    PyTorch automatically enables SDPA fallback instead of FlashAttention-2 on AMD ROCm.
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "bf16", "fp16", "fp32")]
    [string]$Dtype = "bf16",
    [ValidateSet("none", "int8", "int8-dynamic", "fp8", "fp8-dynamic", "int4")]
    [string]$Quantize = "none",
    [string]$RocmWheelIndex = "https://repo.radeon.com/rocm/windows/rocm-rel-6.4/",
    [switch]$SkipBench
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ServerDir = Join-Path $RepoRoot "dexter-server\server"

Write-Host "==> Setting up Dexter-1-0.8B server for AMD ROCm Windows (RX 7900 XTX, dtype=$Dtype, quantize=$Quantize)..." -ForegroundColor Cyan

Push-Location $ServerDir
try {
    uv python install 3.12 | Out-Null
    uv venv --python 3.12
    Write-Host "Installing PyTorch + Dexter-server (install AMD Windows HIP/ROCm PyTorch wheel from $RocmWheelIndex if not preinstalled)..."
    uv pip install --index-strategy unsafe-best-match `
        --extra-index-url $RocmWheelIndex `
        -e . pytest pytest-asyncio

    if (-not $SkipBench) {
        .\.venv\Scripts\dexter-server.exe bench --synthetic --device auto --dtype $Dtype --quantize $Quantize --runs 20 --warmup 5
    }
} finally {
    Pop-Location
}

Write-Host "`nStart Dexter server on AMD GPU:" -ForegroundColor Green
Write-Host "  dexter-server\server\.venv\Scripts\dexter-server.exe serve --host 127.0.0.1 --port 8770 --device cuda:0 --dtype $Dtype --quantize $Quantize"
