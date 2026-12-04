#Requires -Version 5.1
<#
.SYNOPSIS
  Install `memory` (Rust AI memory kernel) on Windows with Fail-Closed SHA-256 verification.
.EXAMPLE
  irm https://raw.githubusercontent.com/stone1524/memory/main/install.ps1 | iex
#>
$ErrorActionPreference = 'Stop'

$Repo = 'stone1524/memory'
$Version = if ($env:MEMORY_VERSION) { $env:MEMORY_VERSION.Trim() } else { 'latest' }
$InstallDir = if ($env:MEMORY_INSTALL_DIR) { $env:MEMORY_INSTALL_DIR.Trim() } else { Join-Path $env:LOCALAPPDATA 'memory\bin' }
$Asset = 'memory-x86_64-pc-windows-msvc.exe'

if ($Version -eq 'latest') {
    $BaseUrl = "https://github.com/$Repo/releases/latest/download"
} else {
    $Tag = if ($Version.StartsWith('v')) { $Version } else { "v$Version" }
    $BaseUrl = "https://github.com/$Repo/releases/download/$Tag"
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("memory-install-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $BinTmp = Join-Path $TmpDir $Asset
    $SumsTmp = Join-Path $TmpDir 'SHA256SUMS.txt'

    Write-Host "[memory] Downloading $Asset ($Version)..." -ForegroundColor Cyan
    Invoke-WebRequest -UseBasicParsing -Uri "$BaseUrl/$Asset" -OutFile $BinTmp
    Invoke-WebRequest -UseBasicParsing -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsTmp

    # Fail-Closed SHA-256 verification
    $SumsLines = Get-Content -Path $SumsTmp
    $ExpectedLine = $SumsLines | Where-Object {
        $parts = ($_ -split '\s+')
        $parts.Length -ge 2 -and ($parts[-1].TrimStart('*') -eq $Asset)
    } | Select-Object -First 1

    if (-not $ExpectedLine) {
        throw "Fail-Closed: SHA256SUMS.txt does not contain an entry for $Asset"
    }
    $ExpectedHash = ($ExpectedLine -split '\s+')[0].ToLowerInvariant()
    $ActualHash = (Get-FileHash -Algorithm SHA256 -Path $BinTmp).Hash.ToLowerInvariant()
    if ($ExpectedHash -ne $ActualHash) {
        throw "Fail-Closed: SHA-256 mismatch! expected=$ExpectedHash actual=$ActualHash"
    }
    Write-Host "[memory] SHA-256 verified: $ActualHash" -ForegroundColor Green

    $TargetBin = Join-Path $InstallDir 'memory.exe'
    if (Test-Path $TargetBin) {
        try { & $TargetBin daemon stop | Out-Null } catch { }
        Start-Sleep -Milliseconds 150
        $OldBin = "$TargetBin.old"
        Remove-Item -Force -ErrorAction SilentlyContinue $OldBin
        try {
            Move-Item -Force -Path $TargetBin -Destination $OldBin
        } catch {
            Get-Process -Name memory -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
            Start-Sleep -Milliseconds 200
            Move-Item -Force -Path $TargetBin -Destination $OldBin
        }
    }
    Move-Item -Force -Path $BinTmp -Destination $TargetBin

    # Idempotently add InstallDir to User PATH
    $UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (-not $UserPath) { $UserPath = '' }
    $Segments = $UserPath -split ';' | Where-Object { $_.Trim() -ne '' }
    $NormInstall = $InstallDir.TrimEnd('\').ToLowerInvariant()
    $HasDir = $Segments | Where-Object { $_.TrimEnd('\').ToLowerInvariant() -eq $NormInstall }
    if (-not $HasDir) {
        $NewUserPath = if ($UserPath.Trim() -eq '') { $InstallDir } else { "$UserPath;$InstallDir" }
        [Environment]::SetEnvironmentVariable('Path', $NewUserPath, 'User')
        $env:Path = "$env:Path;$InstallDir"
        Write-Host "[memory] Added $InstallDir to User PATH." -ForegroundColor Green
    }

    $VerOut = & $TargetBin --version
    Write-Host "[memory] Installed $VerOut -> $TargetBin" -ForegroundColor Green
    Write-Host ""
    Write-Host "Next steps:" -ForegroundColor Yellow
    Write-Host "  memory connect --target all --mode auto  # Auto-pick optimal mode per client (hybrid/cli/mcp)"
    Write-Host "  memory connect --target all --mode cli   # Force zero-schema CLI mode everywhere"
    Write-Host "  memory doctor                            # Verify daemon, vectors & audit chain"
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $TmpDir
}
