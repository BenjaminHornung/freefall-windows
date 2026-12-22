<#
.SYNOPSIS
Start or stop the local Freefall model stack on Windows:
  - Holo-3.1 v2 GRPO grounder (:8771)
  - LFM3-1.7B Micro-Planner v5 (:8082)
  - LiquidAI d1-2B verifier on an Intel Arc GPU (:8782)

.PARAMETER Profile
Hardware profile that decides which models stay resident:
  cpu-only  no resident models; UIA, OCR, EchoPath and the fuzzy matcher need no GPU
  igpu      grounder Q4_K_M on the Intel/AMD GPU through Vulkan, nothing else
  rtx4gb    grounder Q8_0 on the NVIDIA GPU, d1-2B verifier only when a separate
            Intel Arc GPU is present (Micro-Planner is opt-in via -MicroPlannerDevice,
            -MicroPlannerModelPath, or -MicroPlannerOnly to save ~1.1 GB VRAM)
  auto      picks one of the above from Win32_VideoController (default)
Explicit -GrounderQuant, -GrounderDevice, -MicroPlannerQuant, -MicroPlannerDevice and
-MicroPlannerOnly always win over the profile.

.PARAMETER GrounderMmprojPath
Vision projector for the grounder. By default the projector next to the grounder model
is used: a projector from another model version makes the grounder click wrong places.

.EXAMPLE
.\start-local-models.ps1 -Profile cpu-only -GrounderDevice cpu -GrounderQuant Q4_K_M
Runs only the grounder, on the CPU.
#>
[CmdletBinding()]
param(
    [ValidateSet("start", "stop", "status")]
    [string]$Action = "start",
    [ValidateSet("auto", "cpu-only", "igpu", "rtx4gb")]
    [string]$Profile = "auto",
    [int]$DexterWsPort = 8770,
    [int]$DexterPort = 8771,
    [int]$VerifierPort = 8782,
    [int]$MicroPlannerPort = 8082,
    [ValidateSet("Q4_K_M", "Q6_K")]
    [string]$MicroPlannerQuant = "Q4_K_M",
    [ValidateSet("auto", "cuda", "vulkan", "cpu")]
    [string]$MicroPlannerDevice = "auto",
    [string]$MicroPlannerModelPath = "",
    [ValidateSet("Q8_0", "Q4_K_M")]
    [string]$GrounderQuant = "Q8_0",
    [ValidateSet("auto", "cuda", "vulkan", "cpu")]
    [string]$GrounderDevice = "auto",
    [string]$GrounderModelPath = "",
    [string]$GrounderMmprojPath = "",
    [switch]$MicroPlannerOnly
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

function Resolve-MicroPlannerModel([string]$ExplicitPath, [string]$Quant) {
    if (-not [string]::IsNullOrWhiteSpace($ExplicitPath)) {
        return $ExplicitPath
    }
    $candidates = @(
        "C:\IFI_SourceCode\models\microplanner-v5\microplanner-v5-$Quant.gguf",
        "C:\IFI_SourceCode\models\microplanner-v5\microplanner-v5-Q4_K_M.gguf",
        "C:\IFI_SourceCode\models\microplanner-v5\microplanner-v5-Q6_K.gguf",
        "C:\IFI_SourceCode\models\microplanner-v4\microplanner-v4-sft-Q6_K.gguf"
    )
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            return $candidate
        }
    }
    return $candidates[0]
}

function Resolve-GrounderModel([string]$ExplicitPath, [string]$Quant, [string]$ModelsRoot = "C:\IFI_SourceCode\models") {
    if (-not [string]::IsNullOrWhiteSpace($ExplicitPath)) {
        return $ExplicitPath
    }
    foreach ($sub in @("grounder-v3", "grounder-v2")) {
        $dir = Join-Path $ModelsRoot $sub
        if (Test-Path $dir) {
            foreach ($q in @($Quant, "Q8_0", "Q4_K_M")) {
                foreach ($pattern in @("grounder-v3-$q*.gguf", "grounder-$q*.gguf")) {
                    $match = Get-ChildItem -Path $dir -Filter $pattern -File -ErrorAction SilentlyContinue |
                        Where-Object { $_.Name -notlike "REJECTED-*" -and $_.Name -notlike "*mmproj*" } |
                        Select-Object -First 1
                    if ($match) { return $match.FullName }
                }
            }
        }
    }
    return (Join-Path $ModelsRoot "grounder-v2\grounder-$Quant-a0.7.gguf")
}

function Resolve-GrounderMmproj([string]$ExplicitPath, [string]$ModelPath) {
    if (-not [string]::IsNullOrWhiteSpace($ExplicitPath)) {
        return $ExplicitPath
    }
    $dir = Split-Path -Parent $ModelPath
    if ([string]::IsNullOrEmpty($dir)) { $dir = "." }
    foreach ($filter in @("mmproj-F16.gguf", "*mmproj*.gguf")) {
        $match = Get-ChildItem -LiteralPath $dir -Filter $filter -File -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($match) { return $match.FullName }
    }
    return "C:\IFI_SourceCode\models\grounder-v2\mmproj-F16.gguf"
}

$IgpuNamePattern = "\b(intel|amd|radeon)\b"
$RtxNamePattern = "nvidia"

function Get-GpuInventory {
    try {
        return @(Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop)
    } catch {
        Write-Host "GPU detection failed ($($_.Exception.Message)); assuming there is no GPU."
        return @()
    }
}

# Same rules as recommend_hardware_profile() in brain/src/freefall/cli.py, which
# `freefall doctor` prints. Win32_VideoController caps AdapterRAM just below 4 GB.
function Get-RecommendedProfile([object[]]$Gpus) {
    $minVramBytes = 3.5GB
    $names = @($Gpus | ForEach-Object { [string]$_.Name })
    $rtx = @($Gpus | Where-Object { $_.Name -match $RtxNamePattern -and [double]$_.AdapterRAM -ge $minVramBytes })
    if ($rtx.Count -gt 0) { return "rtx4gb" }
    if (@($names -match $IgpuNamePattern).Count -gt 0) { return "igpu" }
    return "cpu-only"
}

function Get-ProfilePlan([string]$Name) {
    switch ($Name) {
        "rtx4gb" {
            return @{
                Grounder = $true; GrounderQuant = "Q8_0"; GrounderDevice = "auto"
                MicroPlanner = $false; MicroPlannerDevice = "auto"; Verifier = $true
            }
        }
        "igpu" {
            return @{
                Grounder = $true; GrounderQuant = "Q4_K_M"; GrounderDevice = "vulkan"
                MicroPlanner = $false; MicroPlannerDevice = "vulkan"; Verifier = $false
            }
        }
        default {
            return @{
                Grounder = $false; GrounderQuant = "Q4_K_M"; GrounderDevice = "cpu"
                MicroPlanner = $false; MicroPlannerDevice = "cpu"; Verifier = $false
            }
        }
    }
}

# First llama.cpp Vulkan device whose name matches, for example "Vulkan1". The index
# depends on the machine: an iGPU is Vulkan0 on its own and Vulkan1 next to an RTX.
function Find-VulkanDevice([string]$NamePattern) {
    if (-not (Test-Path $LlamaVulkan)) { return $null }
    # Windows PowerShell turns native stderr output into errors.
    $ErrorActionPreference = "Continue"
    foreach ($line in @(& $LlamaVulkan --list-devices 2>$null)) {
        if ($line -notmatch "^\s*(?<id>Vulkan\d+):\s*(?<name>.+)$") { continue }
        $device = $Matches
        if ($device.name -match $NamePattern) { return $device.id }
    }
    return $null
}

# The matching GPU if there is one, otherwise any Vulkan device.
function Get-PreferredVulkanDevice([string]$NamePattern) {
    foreach ($pattern in @($NamePattern, ".")) {
        $device = Find-VulkanDevice $pattern
        if ($device) { return $device }
    }
    throw "llama-cpp-vulkan found no Vulkan device; use -GrounderDevice cpu or -MicroPlannerDevice cpu"
}

function Test-GrounderHealth([int]$Port) {
    return (Test-HttpHealth "http://127.0.0.1:$Port/v1/health") -or (Test-HttpHealth "http://127.0.0.1:$Port/health")
}

function Test-HttpHealth([string]$Url) {
    try {
        $r = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 2
        return ($r.StatusCode -eq 200)
    } catch {
        return $false
    }
}

# Windows reuses PIDs, so a saved PID counts only while it still runs one of our servers.
function Get-ModelServerProcess([int]$ProcId) {
    return Get-Process -Id $ProcId -ErrorAction SilentlyContinue |
        Where-Object { $_.ProcessName -in @("llama-server", "dexter-server") }
}

function Read-ServerPids {
    $saved = [ordered]@{}
    if (Test-Path $PidFile) {
        try {
            $json = Get-Content $PidFile -Raw | ConvertFrom-Json
            foreach ($prop in $json.PSObject.Properties) { $saved[$prop.Name] = [int]$prop.Value }
        } catch {
            Write-Host "Ignoring unreadable PID file $PidFile ($($_.Exception.Message))"
        }
    }
    return $saved
}

# Saved per server, so a later start or a failed one never loses a running server.
function Save-ServerPid([string]$Name, [int]$ProcId) {
    $saved = Read-ServerPids
    $saved[$Name] = $ProcId
    $saved | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8
}

if ($Action -eq "stop") {
    if (Test-Path $PidFile) {
        $saved = Read-ServerPids
        foreach ($name in $saved.Keys) {
            $procId = $saved[$name]
            $process = Get-ModelServerProcess $procId
            if ($process) {
                $process | Stop-Process -Force -ErrorAction SilentlyContinue
                Write-Host "Stopped $name (PID $procId)"
            } else {
                Write-Host "SKIP $name`: PID $procId is no longer a model server"
            }
        }
        Remove-Item -Force $PidFile -ErrorAction SilentlyContinue
    } else {
        Write-Host "No PID file found at $PidFile"
    }
    exit 0
}

if ($Action -eq "status") {
    [PSCustomObject]@{
        grounder_8771     = Test-GrounderHealth $DexterPort
        d1_verifier_8782  = Test-HttpHealth "http://127.0.0.1:$VerifierPort/health"
        microplanner_8082 = Test-HttpHealth "http://127.0.0.1:$MicroPlannerPort/health"
    } | Format-List
    exit 0
}

if ($Profile -eq "auto") {
    $activeProfile = Get-RecommendedProfile (Get-GpuInventory)
    Write-Host "Hardware profile: $activeProfile (auto-detected; override with -Profile)"
} else {
    $activeProfile = $Profile
    Write-Host "Hardware profile: $activeProfile"
}

$plan = Get-ProfilePlan $activeProfile
if ($PSBoundParameters.ContainsKey("GrounderQuant")) { $plan.GrounderQuant = $GrounderQuant }
if ($GrounderDevice -ne "auto") {
    $plan.Grounder = $true
    $plan.GrounderDevice = $GrounderDevice
}
if ($MicroPlannerDevice -ne "auto" -or -not [string]::IsNullOrWhiteSpace($MicroPlannerModelPath)) {
    $plan.MicroPlanner = $true
    if ($MicroPlannerDevice -ne "auto") {
        $plan.MicroPlannerDevice = $MicroPlannerDevice
    }
}
if ($MicroPlannerOnly) {
    $plan.Grounder = $false
    $plan.Verifier = $false
    $plan.MicroPlanner = $true
}

if (-not ($plan.Grounder -or $plan.MicroPlanner -or $plan.Verifier)) {
    Write-Host "No resident local models for this profile."
    Write-Host "  Local without a GPU: EchoPath, UI Automation, OCR and the fuzzy matcher."
    Write-Host "  Vision steps go to the cloud model."
    Write-Host "  On-demand CPU grounder: -GrounderDevice cpu -GrounderQuant Q4_K_M"
    exit 0
}

$MpModel = Resolve-MicroPlannerModel -ExplicitPath $MicroPlannerModelPath -Quant $MicroPlannerQuant
$GroundModel = Resolve-GrounderModel -ExplicitPath $GrounderModelPath -Quant $plan.GrounderQuant
$GroundMmproj = Resolve-GrounderMmproj -ExplicitPath $GrounderMmprojPath -ModelPath $GroundModel
if ($plan.Grounder -and $GrounderMmprojPath -and -not (Test-Path $GroundMmproj)) {
    throw "Grounder mmproj not found at $GroundMmproj"
}

$expectVerifier = $false
$expectMicroPlanner = $false
$expectDexter = $false

if ($plan.Verifier) {
    $d1Installed = (Test-Path $D1Model) -and (Test-Path $D1Mmproj)
    $arcDevice = if ($d1Installed) { Find-VulkanDevice "\bintel\b.*\barc\b" }
    if ($arcDevice) {
        $expectVerifier = $true
        if (-not (Test-HttpHealth "http://127.0.0.1:$VerifierPort/health")) {
            $vArgs = @(
                "-m", $D1Model,
                "--mmproj", $D1Mmproj,
                "--device", $arcDevice,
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
            Save-ServerPid "d1_verifier" $p.Id
            Write-Host "Started d1-2B Verifier on $arcDevice :$VerifierPort (PID $($p.Id))"
        } else {
            Write-Host "d1-2B Verifier already healthy on :$VerifierPort"
        }
    } elseif ($d1Installed) {
        Write-Host "SKIP d1-2B Verifier: no Intel Arc GPU in llama-cpp-vulkan; the RTX memory is reserved for the grounder"
    } else {
        Write-Host "SKIP d1-2B Verifier: model not installed ($D1Model)"
    }
}

if ($plan.MicroPlanner -and -not (Test-Path $MpModel)) {
    if ($MicroPlannerOnly -or $MicroPlannerDevice -ne "auto" -or $MicroPlannerModelPath) {
        throw "Micro-Planner model not found at $MpModel"
    }
    Write-Host "SKIP Micro-Planner: optional model not installed ($MpModel)"
    $plan.MicroPlanner = $false
}
$expectMicroPlanner = $plan.MicroPlanner
if ($expectMicroPlanner -and -not (Test-HttpHealth "http://127.0.0.1:$MicroPlannerPort/health")) {
    $mpExe = $null
    $mpDeviceLabel = ""
    $extraDeviceArgs = @()
    switch ($plan.MicroPlannerDevice) {
        "cuda" {
            if (-not (Test-Path $LlamaCuda)) { throw "llama-cpp-cuda not found at $LlamaCuda" }
            $mpExe = $LlamaCuda
            $mpDeviceLabel = "CUDA0"
            $extraDeviceArgs = @("-ngl", "99")
        }
        "vulkan" {
            if (-not (Test-Path $LlamaVulkan)) { throw "llama-cpp-vulkan not found at $LlamaVulkan" }
            $mpExe = $LlamaVulkan
            $mpDeviceLabel = Get-PreferredVulkanDevice $IgpuNamePattern
            $extraDeviceArgs = @("--device", $mpDeviceLabel, "-ngl", "99")
        }
        "cpu" {
            $mpExe = if (Test-Path $LlamaCuda) { $LlamaCuda } elseif (Test-Path $LlamaVulkan) { $LlamaVulkan } else { $null }
            if (-not $mpExe) { throw "No llama-server.exe found under C:\IFI_SourceCode\Utils" }
            $mpDeviceLabel = "CPU"
            $extraDeviceArgs = @("-ngl", "0")
        }
        default {
            if (Test-Path $LlamaCuda) {
                $mpExe = $LlamaCuda
                $mpDeviceLabel = "CUDA0"
                $extraDeviceArgs = @("-ngl", "99")
            } elseif (Test-Path $LlamaVulkan) {
                $mpExe = $LlamaVulkan
                $mpDeviceLabel = Get-PreferredVulkanDevice $RtxNamePattern
                $extraDeviceArgs = @("--device", $mpDeviceLabel, "-ngl", "99")
            } else {
                throw "No llama-server.exe found under C:\IFI_SourceCode\Utils"
            }
        }
    }
    $mpArgs = @("-m", $MpModel) + $extraDeviceArgs + @(
        "--parallel", "1",
        "-fa", "on",
        "--ctx-size", "2048",
        "--jinja",
        "--no-reasoning-preserve",
        "--host", "127.0.0.1",
        "--port", "$MicroPlannerPort",
        "--no-webui"
    )
    $mpLabel = Split-Path -Leaf $MpModel
    $p = Start-Process -FilePath $mpExe -ArgumentList $mpArgs -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "microplanner.out.log") `
        -RedirectStandardError (Join-Path $LogDir "microplanner.err.log") -PassThru
    Save-ServerPid "microplanner" $p.Id
    Write-Host "Started Micro-Planner ($mpLabel) on $mpDeviceLabel :$MicroPlannerPort (PID $($p.Id))"
} elseif ($expectMicroPlanner) {
    Write-Host "Micro-Planner already healthy on :$MicroPlannerPort"
}

if ($plan.Grounder) {
    if ((Test-Path $GroundModel) -and (Test-Path $GroundMmproj) -and ((Test-Path $LlamaCuda) -or (Test-Path $LlamaVulkan))) {
        $expectDexter = $true
        if (-not (Test-GrounderHealth $DexterPort)) {
            $grExe = $null
            $grDeviceLabel = ""
            $grDeviceArgs = @()
            switch ($plan.GrounderDevice) {
                "cuda" {
                    if (-not (Test-Path $LlamaCuda)) { throw "llama-cpp-cuda not found at $LlamaCuda" }
                    $grExe = $LlamaCuda
                    $grDeviceLabel = "CUDA0"
                    $grDeviceArgs = @("-ngl", "99")
                }
                "vulkan" {
                    if (-not (Test-Path $LlamaVulkan)) { throw "llama-cpp-vulkan not found at $LlamaVulkan" }
                    $grExe = $LlamaVulkan
                    $grDeviceLabel = Get-PreferredVulkanDevice $IgpuNamePattern
                    $grDeviceArgs = @("--device", $grDeviceLabel, "-ngl", "99")
                }
                "cpu" {
                    $grExe = if (Test-Path $LlamaCuda) { $LlamaCuda } else { $LlamaVulkan }
                    $grDeviceLabel = "CPU"
                    # -ngl 0 alone still puts the vision projector on the GPU.
                    $grDeviceArgs = @("-ngl", "0", "--no-mmproj-offload")
                }
                default {
                    if (Test-Path $LlamaCuda) {
                        $grExe = $LlamaCuda
                        $grDeviceLabel = "CUDA0"
                        $grDeviceArgs = @("-ngl", "99")
                    } else {
                        $grExe = $LlamaVulkan
                        $grDeviceLabel = Get-PreferredVulkanDevice $RtxNamePattern
                        $grDeviceArgs = @("--device", $grDeviceLabel, "-ngl", "99")
                    }
                }
            }
            # 256, not 1024: a full 1366x854 frame needs 1161 tokens anyway, so a
            # higher floor only upscales the Stage-2 zoom crops and doubles their time.
            $grArgs = @("-m", $GroundModel, "--mmproj", $GroundMmproj) + $grDeviceArgs + @(
                "--parallel", "1",
                "-fa", "on",
                "--ctx-size", "4096",
                "--jinja",
                "--image-min-tokens", "256",
                "--host", "127.0.0.1",
                "--port", "$DexterPort",
                "--no-webui"
            )
            $grLabel = Split-Path -Leaf $GroundModel
            $p = Start-Process -FilePath $grExe -ArgumentList $grArgs -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $LogDir "grounder-v2.out.log") `
                -RedirectStandardError (Join-Path $LogDir "grounder-v2.err.log") -PassThru
            Save-ServerPid "grounder_v2" $p.Id
            Write-Host "Started Grounder ($grLabel) on $grDeviceLabel :$DexterPort (PID $($p.Id))"
        } else {
            Write-Host "Grounder already healthy on :$DexterPort"
        }
    } elseif ((Test-Path $DexterExe) -and ($plan.GrounderDevice -in @("auto", "cuda"))) {
        $expectDexter = $true
        if (-not (Test-GrounderHealth $DexterPort)) {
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
            Save-ServerPid "dexter_server" $p.Id
            Write-Host "Started dexter-server (Holo v2 GRPO Q8_0 on CUDA0) :$DexterPort (PID $($p.Id))"
        } else {
            Write-Host "dexter-server already healthy on :$DexterPort"
        }
    } else {
        Write-Host "SKIP Grounder: neither grounder GGUF ($GroundModel) with mmproj ($GroundMmproj) nor dexter-server installed"
    }
}

$deadline = (Get-Date).AddSeconds(60)
while ((Get-Date) -lt $deadline) {
    $okV = (-not $expectVerifier) -or (Test-HttpHealth "http://127.0.0.1:$VerifierPort/health")
    $okM = (-not $expectMicroPlanner) -or (Test-HttpHealth "http://127.0.0.1:$MicroPlannerPort/health")
    $okD = (-not $expectDexter) -or (Test-GrounderHealth $DexterPort)
    if ($okV -and $okM -and $okD) {
        Write-Host "LOCAL MODEL SERVERS HEALTHY!"
        if ($expectDexter) { Write-Host "  FREEFALL_GROUND_URL=http://127.0.0.1:$DexterPort" }
        if ($expectVerifier) { Write-Host "  FREEFALL_VERIFIER_URL=http://127.0.0.1:$VerifierPort" }
        if ($expectMicroPlanner) { Write-Host "  FREEFALL_MICROPLANNER_URL=http://127.0.0.1:$MicroPlannerPort" }
        exit 0
    }
    Start-Sleep -Milliseconds 500
}
throw "Timed out waiting for local model servers to become healthy."
