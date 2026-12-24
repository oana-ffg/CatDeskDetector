#Requires -Version 5.1
<#
.SYNOPSIS
Starts (or restarts with -Restart) CatDeskDetector detached via WMI Win32_Process.Create
so it outlives shell/agent job objects, writing logs to data\server.log.
#>
[CmdletBinding()]
param(
    [switch] $Restart
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$proj = Split-Path -Parent $PSScriptRoot
$dataDir = Join-Path $proj 'data'
New-Item -ItemType Directory -Force -Path $dataDir | Out-Null
$exe = Join-Path $proj '.venv\Scripts\cat-desk-detector.exe'
if (-not (Test-Path $exe)) {
    throw "cat-desk-detector.exe not found at $exe. Run 'uv sync' first."
}
$logPath = Join-Path $dataDir 'server.log'

if ($Restart) {
    $conns = Get-NetTCPConnection -LocalPort 8787 -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        if ($c.OwningProcess -gt 0) {
            Write-Host "Stopping existing listener PID $($c.OwningProcess) on port 8787..."
            Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
        }
    }
    Start-Sleep -Seconds 2
}

try {
    $auth = Invoke-RestMethod -Uri 'http://127.0.0.1:8787/api/auth/status' -TimeoutSec 2
    Write-Host "CatDeskDetector is already running on port 8787 (auth_configured=$($auth.configured))."
    exit 0
} catch {}

$inner = "`"`"$exe`" --project-root `"$proj`" >> `"$logPath`" 2>&1`""
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine      = "cmd.exe /c $inner"
    CurrentDirectory = $proj
}
if ([int]$res.ReturnValue -ne 0) {
    throw "WMI Win32_Process.Create failed with ReturnValue=$($res.ReturnValue)"
}

Write-Host "Launched CatDeskDetector (wrapper PID $($res.ProcessId)). Waiting for http://127.0.0.1:8787 ..."
for ($i = 0; $i -lt 40; $i++) {
    try {
        $auth = Invoke-RestMethod -Uri 'http://127.0.0.1:8787/api/auth/status' -TimeoutSec 2
        Write-Host "CatDeskDetector is LIVE at http://127.0.0.1:8787 (auth_enabled=$($auth.auth_enabled), configured=$($auth.configured))" -ForegroundColor Green
        exit 0
    } catch {}
    Start-Sleep -Milliseconds 500
}

Write-Warning "Server did not become ready in 20s. Recent log:"
Get-Content $logPath -Tail 30 -ErrorAction SilentlyContinue
exit 1
