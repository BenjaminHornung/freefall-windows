<#
.SYNOPSIS
    Run all repository test suites (Brain, Dexter, Rust) with a PASS/FAIL summary.
#>
[CmdletBinding()]
param(
    [ValidateSet("All", "Brain", "Dexter", "Rust")]
    [string]$Suite = "All"
)

$ErrorActionPreference = "Continue"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Results = [System.Collections.Generic.List[object]]::new()

function Invoke-Suite {
    param(
        [string]$Name,
        [scriptblock]$Body
    )

    Write-Host ""
    Write-Host "==> Running $Name suite" -ForegroundColor Cyan
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $exitCode = 1
    try {
        & $Body
        $exitCode = $LASTEXITCODE
        if ($null -eq $exitCode) { $exitCode = 0 }
    } catch {
        Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
        $exitCode = 1
    } finally {
        $sw.Stop()
    }
    $status = if ($exitCode -eq 0) { "PASS" } else { "FAIL" }
    $Results.Add([pscustomobject]@{
        Suite   = $Name
        Status  = $status
        Exit    = $exitCode
        Seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1)
    })
    $color = if ($exitCode -eq 0) { "Green" } else { "Red" }
    Write-Host "<== $Name $status ($([math]::Round($sw.Elapsed.TotalSeconds, 1))s)" -ForegroundColor $color
}

$runBrain = $Suite -in @("All", "Brain")
$runDexter = $Suite -in @("All", "Dexter")
$runRust = $Suite -in @("All", "Rust")

if ($runBrain) {
    Invoke-Suite -Name "Brain" -Body {
        $pytest = Join-Path $RepoRoot "brain\.venv\Scripts\pytest.exe"
        if (-not (Test-Path $pytest)) { throw "Missing Brain pytest executable: $pytest" }
        Push-Location $RepoRoot
        try {
            & $pytest -q brain\tests
        } finally {
            Pop-Location
        }
    }
}

if ($runDexter) {
    Invoke-Suite -Name "Dexter" -Body {
        $pytest = Join-Path $RepoRoot "dexter-server\server\.venv\Scripts\pytest.exe"
        if (-not (Test-Path $pytest)) { throw "Missing Dexter pytest executable: $pytest" }
        $previousCuda = $env:CUDA_VISIBLE_DEVICES
        $env:CUDA_VISIBLE_DEVICES = "-1"
        Push-Location $RepoRoot
        try {
            & $pytest -q dexter-server\server\tests
        } finally {
            Pop-Location
            if ($null -eq $previousCuda) {
                Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
            } else {
                $env:CUDA_VISIBLE_DEVICES = $previousCuda
            }
        }
    }
}

if ($runRust) {
    Invoke-Suite -Name "Rust" -Body {
        $managedCargoHome = "C:\IFI_SourceCode\Utils\Rust\cargo-home"
        $managedRustupHome = "C:\IFI_SourceCode\Utils\Rust\rustup-home"
        $previousCargoHome = $env:CARGO_HOME
        $previousRustupHome = $env:RUSTUP_HOME
        $overrideCargoHome = Test-Path $managedCargoHome
        $overrideRustupHome = Test-Path $managedRustupHome
        if ($overrideCargoHome) { $env:CARGO_HOME = $managedCargoHome }
        if ($overrideRustupHome) { $env:RUSTUP_HOME = $managedRustupHome }
        $managedCargo = Join-Path $managedCargoHome "bin\cargo.exe"
        if (Test-Path $managedCargo) {
            $cargoExe = $managedCargo
        } else {
            $toolchainCargo = Join-Path $managedRustupHome "toolchains\stable-x86_64-pc-windows-msvc\bin\cargo.exe"
            if (Test-Path $toolchainCargo) {
                $cargoExe = $toolchainCargo
            } else {
                $cargo = Get-Command cargo.exe -ErrorAction SilentlyContinue
                $cargoExe = if ($cargo) { $cargo.Source } else { $managedCargo }
            }
        }
        if (-not (Test-Path $cargoExe)) { throw "Missing cargo.exe: $cargoExe" }
        Push-Location (Join-Path $RepoRoot "app-win")
        try {
            & $cargoExe test --workspace --quiet
        } finally {
            Pop-Location
            if ($overrideCargoHome) {
                if ($null -eq $previousCargoHome) {
                    Remove-Item Env:CARGO_HOME -ErrorAction SilentlyContinue
                } else {
                    $env:CARGO_HOME = $previousCargoHome
                }
            }
            if ($overrideRustupHome) {
                if ($null -eq $previousRustupHome) {
                    Remove-Item Env:RUSTUP_HOME -ErrorAction SilentlyContinue
                } else {
                    $env:RUSTUP_HOME = $previousRustupHome
                }
            }
        }
    }
}

Write-Host ""
Write-Host "================ Test Summary ================" -ForegroundColor Cyan
$Results | Format-Table -AutoSize | Out-String | Write-Host

$failed = @($Results | Where-Object { $_.Status -ne "PASS" })
if ($failed.Count -gt 0) {
    Write-Host "FAILED suites: $($failed.Suite -join ', ')" -ForegroundColor Red
    exit 1
}
Write-Host "All selected suites passed." -ForegroundColor Green
exit 0
