<#
.SYNOPSIS
    Read-only Windows Virtual Display Driver (VDD), DWM PiP, and RDP
    child-session readiness report, plus safe installation guidance.
.DESCRIPTION
    This script NEVER downloads or installs software, NEVER elevates or
    bypasses UAC, and NEVER writes to the registry. Use -HelpInstall for
    explicit, manual installation instructions for MikeTheTech's Virtual
    Display Driver.
#>
[CmdletBinding()]
param(
    [switch]$Status,
    [switch]$HelpInstall
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$VddPattern = '(?i)(MttVDD|Virtual Display|Parsec\s*Virtual|ParsecVDA|SudoMaker|IddSample|Indirect Display|Spacedesk|Amyuni|USB Mobile Monitor)'
$MikeTheTechReleasesUrl = 'https://github.com/VirtualDrivers/Virtual-Display-Driver/releases'

function Write-Section {
    param([string]$Title)
    Write-Host "`n== $Title ==" -ForegroundColor Cyan
}

function Get-ObjectProperty {
    param($Object, [string]$Name, $Default = $null)
    if ($null -eq $Object) { return $Default }
    $property = $Object.PSObject.Properties[$Name]
    if ($null -eq $property) { return $Default }
    return $property.Value
}

function Get-RegistryDword {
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

function Get-VideoControllers {
    try {
        return @(Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop)
    } catch {
        try {
            return @(Get-WmiObject -Class Win32_VideoController -ErrorAction Stop)
        } catch {
            return @()
        }
    }
}

function Get-DisplayPnpDevices {
    try {
        return @(Get-CimInstance -ClassName Win32_PnPEntity -Filter "PNPClass = 'Display'" -ErrorAction Stop)
    } catch {
        try {
            return @(Get-CimInstance -ClassName Win32_PnPEntity -ErrorAction Stop |
                Where-Object { (Get-ObjectProperty $_ 'PNPClass') -eq 'Display' })
        } catch {
            return @()
        }
    }
}

function Get-ScreenList {
    try {
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        return @([System.Windows.Forms.Screen]::AllScreens)
    } catch {
        return @()
    }
}

function Show-InstallHelp {
    Write-Host "Freefall Virtual Display Driver (VDD) - manual installation guide" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "No changes were made. This script never downloads, installs, enables RDP," -ForegroundColor Yellow
    Write-Host "writes registry values, or bypasses UAC. You remain in full control." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Good news: Freefall's live PiP mode works immediately on Windows 11" -ForegroundColor Green
    Write-Host "without Administrator privileges and without a VDD (DwmRegisterThumbnail)." -ForegroundColor Green
    Write-Host ""
    Write-Host "Optional upgrade - MikeTheTech Virtual Display Driver (IddCx):" -ForegroundColor Cyan
    Write-Host "  1. Open the official GitHub releases page in your browser:"
    Write-Host "     $MikeTheTechReleasesUrl"
    Write-Host "  2. Read the release notes and README. Download the signed driver package"
    Write-Host "     (MSI/installer or signed driver archive) that matches your Windows version."
    Write-Host "  3. Verify the publisher/signature before installing. Do not install"
    Write-Host "     unsigned or third-party re-uploads."
    Write-Host "  4. Install manually from an elevated shell or installer prompt."
    Write-Host "     Windows will show its own UAC prompt; approve it explicitly."
    Write-Host "     Example (only after you downloaded and reviewed the package):"
    Write-Host "       Start-Process -FilePath '.\MttVDD.msi' -Verb RunAs"
    Write-Host "     or right-click the installer and choose 'Run as administrator'."
    Write-Host "  5. Restart Windows if the installer or README asks you to."
    Write-Host "  6. Re-run this read-only check:"
    Write-Host "       .\scripts\setup-vdd.ps1 -Status"
    Write-Host "  7. Freefall will automatically select 'vdd' mode once a recognized"
    Write-Host "     virtual display is active; otherwise it keeps using 'pip' mode."
    Write-Host ""
    Write-Host "RDP child sessions (optional, Windows Pro/Enterprise only):" -ForegroundColor Cyan
    Write-Host "  - Requires explicit administrator configuration: RDP enabled and"
    Write-Host "    child sessions enabled. This script only inspects readiness."
    Write-Host "  - Do not enable RDP on untrusted networks; follow your organization's"
    Write-Host "    security policy and Windows documentation."
    Write-Host ""
    Write-Host "Read-only status check:"
    Write-Host "  .\scripts\setup-vdd.ps1 -Status"
}

function Show-StatusReport {
    Write-Host "Freefall virtual display and workspace status (read-only)" -ForegroundColor Cyan
    Write-Host "No files, drivers, registry values, or RDP settings are modified."

    Write-Section "Displays"
    $screens = Get-ScreenList
    if ($screens.Count -eq 0) {
        Write-Host "  No interactive displays reported by System.Windows.Forms.Screen."
    } else {
        foreach ($screen in $screens) {
            $deviceName = Get-ObjectProperty $screen 'DeviceName' ''
            $primary = if (Get-ObjectProperty $screen 'Primary' $false) { 'primary' } else { 'secondary' }
            $bounds = Get-ObjectProperty $screen 'Bounds' $null
            $workArea = Get-ObjectProperty $screen 'WorkingArea' $null
            $boundsText = if ($null -ne $bounds) {
                "{0}x{1} at ({2},{3})" -f $bounds.Width, $bounds.Height, $bounds.X, $bounds.Y
            } else { 'unknown' }
            $workText = if ($null -ne $workArea) {
                "{0}x{1} at ({2},{3})" -f $workArea.Width, $workArea.Height, $workArea.X, $workArea.Y
            } else { 'unknown' }
            Write-Host ("  {0} [{1}]  bounds={2}  work={3}" -f $deviceName, $primary, $boundsText, $workText)
        }
    }

    $controllers = Get-VideoControllers
    Write-Host ""
    Write-Host "  Video controllers:"
    if ($controllers.Count -eq 0) {
        Write-Host "    (none reported)"
    } else {
        foreach ($controller in $controllers) {
            $name = [string](Get-ObjectProperty $controller 'Name' 'unknown')
            $status = [string](Get-ObjectProperty $controller 'Status' 'unknown')
            $mode = [string](Get-ObjectProperty $controller 'VideoModeDescription' '')
            $suffix = if ($mode) { "  $mode" } else { '' }
            Write-Host ("    - {0} [{1}]{2}" -f $name, $status, $suffix)
        }
    }

    Write-Section "Virtual Display Driver (IddCx / VDD) detection"
    $vddMatches = @()
    foreach ($controller in $controllers) {
        $name = [string](Get-ObjectProperty $controller 'Name' '')
        $pnpId = [string](Get-ObjectProperty $controller 'PNPDeviceID' '')
        if (($name -match $VddPattern) -or ($pnpId -match $VddPattern)) {
            $status = [string](Get-ObjectProperty $controller 'Status' 'unknown')
            $match = "Video controller: $name [$status]"
            if ($vddMatches -notcontains $match) { $vddMatches += $match }
        }
    }
    $pnpDisplays = Get-DisplayPnpDevices
    foreach ($device in $pnpDisplays) {
        $text = @(
            [string](Get-ObjectProperty $device 'Name' '')
            [string](Get-ObjectProperty $device 'Manufacturer' '')
            [string](Get-ObjectProperty $device 'PNPDeviceID' '')
            [string](Get-ObjectProperty $device 'Service' '')
        ) -join ' '
        if ($text -match $VddPattern) {
            $name = [string](Get-ObjectProperty $device 'Name' 'unknown')
            $status = [string](Get-ObjectProperty $device 'Status' 'unknown')
            $match = "Display PnP device: $name [$status]"
            if ($vddMatches -notcontains $match) { $vddMatches += $match }
        }
    }
    if ($vddMatches.Count -gt 0) {
        Write-Host "  Recognized VDD / virtual display driver detected:" -ForegroundColor Green
        foreach ($match in $vddMatches) { Write-Host "    - $match" }
        Write-Host "  Freefall workspace mode: vdd (virtual monitor work area)" -ForegroundColor Green
        $vddAvailable = $true
    } else {
        Write-Host "  No recognized IddCx / VDD display adapter is currently installed." -ForegroundColor Yellow
        Write-Host "  Freefall workspace mode: pip (DwmRegisterThumbnail, no admin needed)" -ForegroundColor Green
        $vddAvailable = $false
    }
    Write-Host "  Install guidance (manual, no automatic changes): .\scripts\setup-vdd.ps1 -HelpInstall"

    Write-Section "Live Picture-in-Picture (DWM) readiness"
    $dwmRunning = @(Get-Process -Name dwm -ErrorAction SilentlyContinue).Count -gt 0
    Write-Host ("  DWM compositor process running: {0}" -f $(if ($dwmRunning) { 'yes' } else { 'no' }))
    Write-Host "  Pip mode uses DwmRegisterThumbnail + WS_EX_NOACTIVATE; it requires"
    Write-Host "  no Administrator privileges on Windows 11."

    Write-Section "RDP Child Session readiness (read-only)"
    $systemRoot = if ($env:SystemRoot) { $env:SystemRoot } else { 'C:\Windows' }
    $mstscaxPath = Join-Path $systemRoot 'System32\mstscax.dll'
    $mstscaxPresent = Test-Path -LiteralPath $mstscaxPath -PathType Leaf
    $denyValue = Get-RegistryDword -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\Terminal Server' -Name 'fDenyTSConnections'
    $childValue = Get-RegistryDword -Path 'HKLM:\SOFTWARE\Microsoft\Terminal Server Client' -Name 'EnableChildSessions'
    $rdpEnabled = ($null -ne $denyValue) -and ($denyValue -eq 0)
    $childEnabled = ($null -ne $childValue) -and ($childValue -ne 0)
    $rdpReady = $mstscaxPresent -and $rdpEnabled -and $childEnabled

    Write-Host ("  mstscax.dll present:        {0}" -f $(if ($mstscaxPresent) { 'yes' } else { 'no' }))
    if ($null -eq $denyValue) {
        Write-Host "  fDenyTSConnections:         not readable/configured"
    } else {
        Write-Host ("  fDenyTSConnections:         {0} ({1})" -f $denyValue, $(if ($rdpEnabled) { 'RDP enabled' } else { 'RDP disabled' }))
    }
    if ($null -eq $childValue) {
        Write-Host "  EnableChildSessions:        not configured"
    } else {
        Write-Host ("  EnableChildSessions:        {0} ({1})" -f $childValue, $(if ($childEnabled) { 'enabled' } else { 'disabled' }))
    }
    Write-Host ("  RDP child-session ready:    {0}" -f $(if ($rdpReady) { 'YES' } else { 'NO' }))
    if (-not $rdpReady) {
        Write-Host "  This script will not enable RDP or change child-session settings."
        Write-Host "  Configure them explicitly as Administrator only if you intend to use RDP."
    } else {
        Write-Host "  Prerequisites are present on Windows Pro/Enterprise; connect explicitly"
        Write-Host "  with an RDP client when you choose to use rdp-child mode."
    }

    Write-Section "Recommended Freefall workspace mode"
    if ($vddAvailable) {
        Write-Host "  vdd  (active virtual display found)" -ForegroundColor Green
    } else {
        Write-Host "  pip  (works immediately without Administrator privileges)" -ForegroundColor Green
    }
}

if ($HelpInstall) {
    Show-InstallHelp
    return
}

# -Status is the default behavior when no switch is supplied.
Show-StatusReport
