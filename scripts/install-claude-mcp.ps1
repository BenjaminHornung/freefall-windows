<#
.SYNOPSIS
    Registers Freefall Brain as a stdio MCP server for Claude Code on Windows.
.NOTES
    Never stores real API keys in files checked into git. Replace placeholders or pass secrets via environment.
#>
[CmdletBinding()]
param(
    [string]$Scope = "user",
    [switch]$AllowLive,
    [string]$TargetApp = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$FreefallExe = Join-Path $RepoRoot "brain\.venv\Scripts\freefall.exe"

if (-not (Test-Path $FreefallExe)) {
    throw "brain\.venv\Scripts\freefall.exe not found. Run scripts\setup-windows.ps1 first."
}

$envPairs = @(
    "-e", "FREEFALL_DECIDER=local",
    "-e", "FREEFALL_POINTER=dexter",
    "-e", "FREEFALL_DEXTER_URL=ws://127.0.0.1:8770/ws"
)
if ($AllowLive) {
    $envPairs += @("-e", "FREEFALL_MCP_ALLOW_LIVE=1")
}
if ($TargetApp) {
    $envPairs += @("-e", "FREEFALL_TARGET_APP=$TargetApp")
}

if (Get-Command claude -ErrorAction SilentlyContinue) {
    Write-Host "Registering 'freefall' MCP server in Claude Code (scope=$Scope, Zero-API + Dexter)..." -ForegroundColor Cyan
    & claude mcp add --scope $Scope freefall @envPairs -- $FreefallExe mcp
    Write-Host "Done! Verify inside Claude Code using /mcp." -ForegroundColor Green
} else {
    Write-Warning "'claude' CLI not found on PATH. Add this block manually to ~/.claude.json (or opencode.json / ~/.codex/config.toml):"
    $escapedExe = $FreefallExe -replace '\\', '\\'
    Write-Host @"
{
  "mcpServers": {
    "freefall": {
      "command": "$escapedExe",
      "args": ["mcp"],
      "env": {
        "FREEFALL_DECIDER": "local",
        "FREEFALL_POINTER": "dexter",
        "FREEFALL_DEXTER_URL": "ws://127.0.0.1:8770/ws",
        "FREEFALL_MCP_ALLOW_LIVE": "$(if ($AllowLive) { '1' } else { '0' })",
        "FREEFALL_TARGET_APP": "$TargetApp"
      }
    }
  }
}
"@
}
