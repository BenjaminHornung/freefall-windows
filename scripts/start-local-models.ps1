<#
.SYNOPSIS
Start or stop the local split-GPU Freefall model stack on Windows:
  - RTX PRO 500 (CUDA0): dexter-server (Holo-3.1 v2 GRPO Q8_0 grounder on :8771) + LFM3-1.7B Micro-Planner v4 (:8082)
  - Intel Arc Pro 140T (Vulkan1): LiquidAI d1-2B verifier (:8782)
#>
[CmdletBinding()]
param(
    [ValidateSet("start", "stop", "status")]
    [string]$Action = "start",
    [int]$DexterWsPort = 8770,
    [int]$DexterPort = 8771,
    [int]$VerifierPort = 8782,
    [int]$MicroPlannerPort = 8082
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$LogDir = "C:\IFI_SourceCode\tmp\freefall-stack-logs"
$PidFile = Join-Path $LogDir "local-models.pids.json"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$LlamaVulkan = "C:\IFI_SourceCode\Utils\llama-cpp-vulkan\llama-server.exe"
$LlamaCuda = "C:\IFI_SourceCode\Utils\llama-cpp-cuda\llama-server.exe"
$DexterExe = Join-Path $RepoRoot "dexter-server\server\.venv\Scripts\dexter-server.exe"
$D1Model = "C:\IFI_SourceCode\models\d1-2b\d1-2B-Q8_0.gguf"
$D1Mmproj = "C:\IFI_SourceCode\models\d1-2b\mmproj-d1-2B-F16.gguf"
$MpModel = "C:\IFI_SourceCode\models\microplanner-v4\microplanner-v4-sft-Q6_K.gguf"

function Test-HttpHealth([string]$Url) {
    try {
        $r = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 2
        return ($r.StatusCode -eq 200)
    } catch {
        return $false
    }
}

if ($Action -eq "stop") {
    if (Test-Path $PidFile) {
        $saved = Get-Content $PidFile -Raw | ConvertFrom-Json
        foreach ($prop in $saved.PSObject.Properties) {
            $procId = [int]$prop.Value
            try {
                Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
                Write-Host "Stopped $($prop.Name) (PID $procId)"
            } catch {}
        }
        Remove-Item -Force $PidFile -ErrorAction SilentlyContinue
    } else {
        Write-Host "No PID file found at $PidFile"
    }
    exit 0
}

if ($Action -eq "status") {
    [PSCustomObject]@{
        dexter_grounder_8771 = Test-HttpHealth "http://127.0.0.1:$DexterPort/v1/health"
        d1_verifier_8782     = Test-HttpHealth "http://127.0.0.1:$VerifierPort/health"
        microplanner_8082    = Test-HttpHealth "http://127.0.0.1:$MicroPlannerPort/health"
    } | Format-List
    exit 0
}

$pids = @{}

if (-not (Test-HttpHealth "http://127.0.0.1:$VerifierPort/health")) {
    $vArgs = @(
        "-m", $D1Model,
        "--mmproj", $D1Mmproj,
        "--device", "Vulkan1",
        "-ngl", "99",
        "--parallel", "1",
        "-fa", "on",
        "--cache-ram", "512",
        "--ctx-size", "4096",
        "-b", "2048",
        "-ub", "2048",
        "--host", "127.0.0.1",
        "--port", "$VerifierPort",
        "--no-webui"
    )
    $p = Start-Process -FilePath $LlamaVulkan -ArgumentList $vArgs -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "d1-verifier.out.log") `
        -RedirectStandardError (Join-Path $LogDir "d1-verifier.err.log") -PassThru
    $pids["d1_verifier"] = $p.Id
    Write-Host "Started d1-2B Verifier on Vulkan1 :$VerifierPort (PID $($p.Id))"
} else {
    Write-Host "d1-2B Verifier already healthy on :$VerifierPort"
}

if (-not (Test-HttpHealth "http://127.0.0.1:$MicroPlannerPort/health")) {
    $useCudaMp = Test-Path $LlamaCuda
    $mpExe = if ($useCudaMp) { $LlamaCuda } else { $LlamaVulkan }
    $mpArgs = @(
        "-m", $MpModel,
        "-ngl", "99",
        "--parallel", "1",
        "-fa", "on",
        "--cache-reuse", "128",
        "--ctx-size", "2048",
        "--jinja",
        "--host", "127.0.0.1",
        "--port", "$MicroPlannerPort",
        "--no-webui"
    )
    if (-not $useCudaMp) {
        $mpArgs = @("-m", $MpModel, "--device", "Vulkan1") + $mpArgs[2..($mpArgs.Length - 1)]
    }
    $mpDeviceLabel = if ($useCudaMp) { "CUDA0" } else { "Vulkan1" }
    $p = Start-Process -FilePath $mpExe -ArgumentList $mpArgs -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "microplanner-v4.out.log") `
        -RedirectStandardError (Join-Path $LogDir "microplanner-v4.err.log") -PassThru
    $pids["microplanner_v4"] = $p.Id
    Write-Host "Started Micro-Planner v4 SFT on $mpDeviceLabel :$MicroPlannerPort (PID $($p.Id))"
} else {
    Write-Host "Micro-Planner v4 already healthy on :$MicroPlannerPort"
}

if (-not (Test-HttpHealth "http://127.0.0.1:$DexterPort/v1/health")) {
    $dArgs = @(
        "serve",
        "--host", "127.0.0.1",
        "--port", "$DexterWsPort",
        "--http-port", "$DexterPort",
        "--lanes", "ground",
        "--ground-model", "deixis-0.8b",
        "--device", "cuda:0"
    )
    $p = Start-Process -FilePath $DexterExe -ArgumentList $dArgs `
        -WorkingDirectory (Join-Path $RepoRoot "dexter-server\server") -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "dexter-server.out.log") `
        -RedirectStandardError (Join-Path $LogDir "dexter-server.err.log") -PassThru
    $pids["dexter_server"] = $p.Id
    Write-Host "Started dexter-server (Holo v2 GRPO Q8_0 on CUDA0) :$DexterPort (PID $($p.Id))"
} else {
    Write-Host "dexter-server already healthy on :$DexterPort"
}

if ($pids.Count -gt 0) {
    $pids | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8
}

$deadline = (Get-Date).AddSeconds(60)
while ((Get-Date) -lt $deadline) {
    $okV = Test-HttpHealth "http://127.0.0.1:$VerifierPort/health"
    $okM = Test-HttpHealth "http://127.0.0.1:$MicroPlannerPort/health"
    $okD = Test-HttpHealth "http://127.0.0.1:$DexterPort/v1/health"
    if ($okV -and $okM -and $okD) {
        Write-Host "ALL 3 LOCAL MODEL SERVERS HEALTHY!"
        Write-Host "  FREEFALL_GROUND_URL=http://127.0.0.1:$DexterPort"
        Write-Host "  FREEFALL_VERIFIER_URL=http://127.0.0.1:$VerifierPort"
        Write-Host "  FREEFALL_MICROPLANNER_URL=http://127.0.0.1:$MicroPlannerPort"
        exit 0
    }
    Start-Sleep -Milliseconds 500
}
throw "Timed out waiting for local model servers to become healthy."
