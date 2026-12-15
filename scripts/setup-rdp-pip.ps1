<#
.SYNOPSIS
    Opt-in Windows RDP loopback child-session PiP setup helper for Freefall.
.DESCRIPTION
    -Status (default) is strictly read-only: it inspects Windows edition,
    Administrator status, mstscax.dll, atl.dll, registered MsTscAx ProgIDs,
    wtsapi32!WTSIsChildSessionsEnabled, wtsapi32!WTSGetChildSessionId, and
    read-only registry flags. It never writes registry values, installs
    software, enables RDP, or elevates.

    -Enable and -Disable are explicit Administrator-only actions. If the
    current PowerShell is not elevated, the script exits cleanly with the
    exact copy-paste Administrator PowerShell command and changes nothing.
    It never bypasses UAC. When elevated, it calls the documented Windows API
    wtsapi32!WTSEnableChildSessions and verifies the resulting state.

    Freefall never enables RDP child sessions automatically. Without opt-in,
    workspace mode "auto" cleanly falls back to VDD or zero-admin DWM PiP.
.PARAMETER Status
    Show the read-only RDP child-session readiness report (default).
.PARAMETER Enable
    Explicitly enable Windows child sessions via WTSEnableChildSessions(TRUE)
    from an elevated Administrator PowerShell.
.PARAMETER Disable
    Explicitly disable Windows child sessions via WTSEnableChildSessions(FALSE)
    from an elevated Administrator PowerShell.
#>
[CmdletBinding()]
param(
    [switch]$Status,
    [switch]$Enable,
    [switch]$Disable
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (($Enable -and $Disable) -or ($Status -and ($Enable -or $Disable))) {
    throw "Choose only one of -Status, -Enable, or -Disable."
}

$RunningOnWindows = ([System.Environment]::OSVersion.Platform -eq [System.PlatformID]::Win32NT)
$SystemRoot = if ($env:SystemRoot) { $env:SystemRoot } else { "C:\Windows" }
$ScriptPath = if ($PSCommandPath) { $PSCommandPath } else { $MyInvocation.MyCommand.Path }
$QuotedScriptPath = "'" + ($ScriptPath -replace "'", "''") + "'"

function Test-IsAdministrator {
    if (-not $RunningOnWindows) { return $false }
    try {
        $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent()
        $principal = [System.Security.Principal.WindowsPrincipal]::new($identity)
        return $principal.IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)
    } catch {
        return $false
    }
}

function Ensure-WtsNative {
    if (-not $RunningOnWindows) { return }
    if ("Freefall.RdpPip.NativeWts" -as [type]) { return }
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

namespace Freefall.RdpPip {
    public static class NativeWts {
        [DllImport("wtsapi32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool WTSIsChildSessionsEnabled(out int pbEnabled);

        [DllImport("wtsapi32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool WTSGetChildSessionId(out uint pSessionId);

        [DllImport("wtsapi32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool WTSEnableChildSessions([MarshalAs(UnmanagedType.Bool)] bool bEnable);
    }
}
"@
}

function Get-Win32ErrorMessage {
    param([int]$Code)
    if ($Code -eq 0) { return "success" }
    try {
        return ([System.ComponentModel.Win32Exception]::new($Code)).Message
    } catch {
        return "Win32 error $Code"
    }
}

function Get-ChildSessionsState {
    $state = [pscustomobject]@{
        Supported = $false
        CallSucceeded = $false
        Enabled = $false
        Win32Error = 0
    }
    if (-not $RunningOnWindows) { return $state }
    try {
        Ensure-WtsNative
        $state.Supported = $true
        $enabledValue = [int]0
        $ok = [Freefall.RdpPip.NativeWts]::WTSIsChildSessionsEnabled([ref]$enabledValue)
        if ($ok) {
            $state.CallSucceeded = $true
            $state.Enabled = ($enabledValue -ne 0)
        }
        $state.Win32Error = [System.Runtime.InteropServices.Marshal]::GetLastWin32Error()
    } catch {
        $state.Supported = $false
    }
    return $state
}

function Get-ChildSessionIdState {
    $state = [pscustomobject]@{
        CallSucceeded = $false
        SessionId = $null
        Win32Error = 0
    }
    if (-not $RunningOnWindows) { return $state }
    try {
        Ensure-WtsNative
        $sessionId = [uint32]0
        $ok = [Freefall.RdpPip.NativeWts]::WTSGetChildSessionId([ref]$sessionId)
        if ($ok) {
            $state.CallSucceeded = $true
            if ($sessionId -ne [uint32]::MaxValue) {
                $state.SessionId = [int]$sessionId
            }
        }
        $state.Win32Error = [System.Runtime.InteropServices.Marshal]::GetLastWin32Error()
    } catch {
        $state.CallSucceeded = $false
    }
    return $state
}

function Get-RegistryDwordOrNull {
    param([string]$Path, [string]$Name)
    try {
        $key = Get-Item -LiteralPath $Path -ErrorAction Stop
        $raw = $key.GetValue($Name, $null)
        if ($null -eq $raw) { return $null }
        return [int]$raw
    } catch {
        return $null
    }
}

function Get-RegisteredMstscaxProgIds {
    $found = @()
    foreach ($version in 13..8) {
        $progId = "MsTscAx.MsTscAx.$version"
        try {
            Get-Item -LiteralPath "Registry::HKEY_CLASSES_ROOT\$progId" -ErrorAction Stop | Out-Null
            $found += $progId
        } catch {
        }
    }
    return @($found)
}

function Get-NewestUsableMstscaxProgId {
    param([string[]]$Registered)
    foreach ($progId in $Registered) {
        $comObject = $null
        try {
            $comObject = New-Object -ComObject $progId -ErrorAction Stop
            return $progId
        } catch {
        } finally {
            if ($null -ne $comObject) {
                try {
                    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($comObject) | Out-Null
                } catch {
                }
                $comObject = $null
            }
        }
    }
    return $null
}

function Get-OsDescription {
    if ($RunningOnWindows) {
        try {
            $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
            return [pscustomobject]@{
                Caption = [string]$os.Caption
                Version = [string]$os.Version
                Build = [string]$os.BuildNumber
            }
        } catch {
            try {
                $os = Get-WmiObject -Class Win32_OperatingSystem -ErrorAction Stop
                return [pscustomobject]@{
                    Caption = [string]$os.Caption
                    Version = [string]$os.Version
                    Build = [string]$os.BuildNumber
                }
            } catch {
            }
        }
    }
    return [pscustomobject]@{
        Caption = [System.Environment]::OSVersion.VersionString
        Version = [System.Environment]::OSVersion.Version.ToString()
        Build = ""
    }
}

function Write-ElevationGuidance {
    param([string]$ActionSwitch)
    Write-Host ""
    Write-Host "Administrator privileges are required for $ActionSwitch. No changes were made." -ForegroundColor Yellow
    Write-Host "Freefall never elevates or bypasses UAC. Open an Administrator PowerShell," -ForegroundColor Yellow
    Write-Host "(right-click Windows Terminal / PowerShell -> Run as administrator) and run:" -ForegroundColor Yellow
    Write-Host ""
    Write-Host ("    & " + $QuotedScriptPath + " " + $ActionSwitch) -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Or start an elevated PowerShell explicitly (Windows shows its normal UAC prompt):" -ForegroundColor Yellow
    Write-Host ("    Start-Process -FilePath 'pwsh' -Verb RunAs -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File'," + $QuotedScriptPath + ",'" + $ActionSwitch + "'") -ForegroundColor DarkGray
    Write-Host ""
    Write-Host "Without child sessions, Freefall mode=auto stays on vdd or zero-admin DWM pip." -ForegroundColor Green
}

function Show-StatusReport {
    $os = Get-OsDescription
    $isAdmin = Test-IsAdministrator
    $mstscaxPath = Join-Path $SystemRoot "System32\mstscax.dll"
    $atlPath = Join-Path $SystemRoot "System32\atl.dll"
    $mstscaxPresent = Test-Path -LiteralPath $mstscaxPath -PathType Leaf
    $atlPresent = Test-Path -LiteralPath $atlPath -PathType Leaf

    $registeredProgIds = @(Get-RegisteredMstscaxProgIds)
    $usableProgId = $null
    if ($RunningOnWindows -and $registeredProgIds.Count -gt 0) {
        $usableProgId = Get-NewestUsableMstscaxProgId -Registered $registeredProgIds
    }
    $newestRegistered = if ($registeredProgIds.Count -gt 0) { $registeredProgIds[0] } else { $null }

    $childState = Get-ChildSessionsState
    $childSessionIdState = Get-ChildSessionIdState
    $denyValue = Get-RegistryDwordOrNull -Path "HKLM:\SYSTEM\CurrentControlSet\Control\Terminal Server" -Name "fDenyTSConnections"
    $enableChildSessionsValue = Get-RegistryDwordOrNull -Path "HKLM:\SOFTWARE\Microsoft\Terminal Server Client" -Name "EnableChildSessions"

    $isHomeEdition = ($os.Caption -match "(?i)\bHome\b")
    $childSessionsEnabled = $childState.Enabled
    if (-not $childState.CallSucceeded) {
        $childSessionsEnabled = ($null -ne $enableChildSessionsValue) -and ($enableChildSessionsValue -ne 0)
    }
    $rdpChildReady = $mstscaxPresent -and $atlPresent -and $childSessionsEnabled -and ($null -ne $usableProgId) -and (-not $isHomeEdition)

    Write-Host "Freefall RDP loopback child-session PiP status (read-only)" -ForegroundColor Cyan
    Write-Host "No files, registry values, RDP settings, or WTS child-session settings were changed."
    Write-Host ""
    Write-Host ("  OS edition:                    {0}" -f $os.Caption)
    Write-Host ("  OS build:                      {0} {1}" -f $os.Version, $os.Build)
    Write-Host ("  Windows Home unsupported:      {0}" -f $(if ($isHomeEdition) { "yes (use pip/vdd fallback)" } else { "no" }))
    Write-Host ("  Running as Administrator:      {0}" -f $(if ($isAdmin) { "yes" } else { "no" }))
    Write-Host ("  mstscax.dll present:           {0} ({1})" -f $(if ($mstscaxPresent) { "yes" } else { "no" }), $mstscaxPath)
    Write-Host ("  atl.dll present:               {0} ({1})" -f $(if ($atlPresent) { "yes" } else { "no" }), $atlPath)
    if ($registeredProgIds.Count -gt 0) {
        Write-Host ("  MsTscAx ProgIDs registered:    {0}" -f ($registeredProgIds -join ", "))
        Write-Host ("  Newest registered ProgID:      {0}" -f $newestRegistered)
        Write-Host ("  Newest usable ProgID:          {0}" -f $(if ($usableProgId) { $usableProgId } else { "none instantiable" }))
    } else {
        Write-Host "  MsTscAx ProgIDs registered:    none (looked for MsTscAx.MsTscAx.13..8)"
    }
    Write-Host ("  WTSIsChildSessionsEnabled:     {0}" -f $(if ($childState.CallSucceeded) { if ($childState.Enabled) { "True (enabled)" } else { "False (disabled)" } } else { "unavailable (Win32 error " + $childState.Win32Error + ": " + (Get-Win32ErrorMessage -Code $childState.Win32Error) + ")" }))
    if ($childSessionIdState.CallSucceeded) {
        if ($null -ne $childSessionIdState.SessionId) {
            Write-Host ("  WTSGetChildSessionId:          {0}" -f $childSessionIdState.SessionId)
        } else {
            Write-Host "  WTSGetChildSessionId:          returned no active child session"
        }
    } else {
        Write-Host ("  WTSGetChildSessionId:          not available (Win32 error {0}: {1})" -f $childSessionIdState.Win32Error, (Get-Win32ErrorMessage -Code $childSessionIdState.Win32Error))
    }
    if ($null -eq $denyValue) {
        Write-Host "  fDenyTSConnections:            not readable"
    } else {
        Write-Host ("  fDenyTSConnections:            {0} (inbound network RDP is informational only)" -f $denyValue)
    }
    if ($null -eq $enableChildSessionsValue) {
        Write-Host "  EnableChildSessions registry:  not configured"
    } else {
        Write-Host ("  EnableChildSessions registry:  {0}" -f $enableChildSessionsValue)
    }
    Write-Host ""
    if ($rdpChildReady) {
        Write-Host "  RDP child-session ready:       YES" -ForegroundColor Green
        Write-Host "  Explicit mode='rdp-child' is ready (local loopback ConnectToChildSession PiP)."
        Write-Host "  mode='auto' stays on zero-login 'vdd' or DWM 'pip' to avoid login prompts."
        Write-Host "  Disable explicitly with: .\scripts\setup-rdp-pip.ps1 -Disable (Admin)."
    } else {
        Write-Host "  RDP child-session ready:       NO" -ForegroundColor Yellow
        if ($isHomeEdition) {
            Write-Host "  Windows Home cannot host RDP child sessions. Freefall automatically uses" -ForegroundColor Green
            Write-Host "  'vdd' when a virtual display is present, otherwise zero-admin DWM 'pip'." -ForegroundColor Green
        } else {
            Write-Host "  Freefall mode=auto cleanly falls back to 'vdd' or zero-admin DWM 'pip'." -ForegroundColor Green
            Write-Host "  Optional explicit opt-in (Administrator PowerShell):" -ForegroundColor Cyan
            Write-Host ("    & " + $QuotedScriptPath + " -Enable") -ForegroundColor Cyan
        }
    }
}

function Invoke-ChildSessionsToggle {
    param([bool]$EnableChildSessions)
    $actionName = if ($EnableChildSessions) { "enable" } else { "disable" }
    $actionSwitch = if ($EnableChildSessions) { "-Enable" } else { "-Disable" }

    if (-not $RunningOnWindows) {
        Write-Host "RDP child sessions are only available on Windows Pro/Enterprise. No changes were made." -ForegroundColor Yellow
        exit 0
    }

    if (-not (Test-IsAdministrator)) {
        Write-ElevationGuidance -ActionSwitch $actionSwitch
        exit 0
    }

    $os = Get-OsDescription
    if ($EnableChildSessions -and ($os.Caption -match "(?i)\bHome\b")) {
        Write-Host "Windows Home does not support RDP child sessions. No changes were made." -ForegroundColor Yellow
        Write-Host "Freefall automatically falls back to vdd or zero-admin DWM pip mode." -ForegroundColor Green
        exit 1
    }

    Ensure-WtsNative
    Write-Host ("Explicit Administrator request: {0} Windows RDP child sessions..." -f $actionName) -ForegroundColor Cyan
    $ok = [Freefall.RdpPip.NativeWts]::WTSEnableChildSessions($EnableChildSessions)
    $win32Error = [System.Runtime.InteropServices.Marshal]::GetLastWin32Error()
    if (-not $ok) {
        Write-Host ("WTSEnableChildSessions({0}) failed (Win32 error {1}: {2})." -f $(if ($EnableChildSessions) { "TRUE" } else { "FALSE" }), $win32Error, (Get-Win32ErrorMessage -Code $win32Error)) -ForegroundColor Red
        exit 1
    }

    $state = Get-ChildSessionsState
    if (-not $state.CallSucceeded) {
        Write-Host ("WTSEnableChildSessions succeeded, but WTSIsChildSessionsEnabled verification failed (Win32 error {0})." -f $state.Win32Error) -ForegroundColor Red
        exit 1
    }
    if ($state.Enabled -ne $EnableChildSessions) {
        Write-Host ("WTSEnableChildSessions completed, but WTSIsChildSessionsEnabled reported {0} instead of {1}." -f $state.Enabled, $EnableChildSessions) -ForegroundColor Red
        exit 1
    }

    if ($EnableChildSessions) {
        Write-Host "RDP child sessions are now enabled (WTSIsChildSessionsEnabled = True)." -ForegroundColor Green
        Write-Host "Windows may require a sign-out or reboot before the child session is available."
        Write-Host "This script did not enable an inbound network RDP listener."
        Write-Host "Run .\scripts\setup-rdp-pip.ps1 -Status to verify readiness."
        Write-Host "Reverse explicitly as Administrator with: .\scripts\setup-rdp-pip.ps1 -Disable"
    } else {
        Write-Host "RDP child sessions are now disabled (WTSIsChildSessionsEnabled = False)." -ForegroundColor Green
        Write-Host "Freefall workspace mode auto will fall back to vdd or zero-admin DWM pip."
    }
}

if ($Enable) {
    Invoke-ChildSessionsToggle -EnableChildSessions $true
    exit 0
}

if ($Disable) {
    Invoke-ChildSessionsToggle -EnableChildSessions $false
    exit 0
}

# -Status is the default when no switch is supplied.
Show-StatusReport
exit 0
