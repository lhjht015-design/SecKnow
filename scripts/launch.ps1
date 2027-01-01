[CmdletBinding()]
param([switch]$Check, [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $root
if (-not $env:UV_CACHE_DIR) { $env:UV_CACHE_DIR = Join-Path $root '.uv-cache' }
if (-not $env:UV_PYTHON_INSTALL_DIR) { $env:UV_PYTHON_INSTALL_DIR = Join-Path $root '.uv-python' }
$env:PYTHONUTF8 = '1'
$env:SECKNOW_HOST = '127.0.0.1'
$env:SECKNOW_EMBEDDED_WORKER = 'true'
$python = Join-Path $root '.venv\Scripts\python.exe'

function Get-SetupCommand([string]$name, [string]$package) {
    $found = Get-Command $name -ErrorAction SilentlyContinue
    if (-not $found) {
        if ($Check -or -not (Get-Command winget.exe -ErrorAction SilentlyContinue)) {
            throw "Install $package and launch again."
        }
        Write-Host "SecKnow needs $package. Windows will prompt for installation."
        & winget.exe install --exact --id $package --source winget | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "$package installation failed." }
        $env:Path = $env:Path + ';' + [Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')
        $found = Get-Command $name -ErrorAction SilentlyContinue
    }
    if (-not $found) { throw "Please restart this launcher after installing $package." }
    return $found.Source
}
function Test-NewerFile([string]$output, [string[]]$inputs) {
    if (-not (Test-Path -LiteralPath $output)) { return $true }
    $time = (Get-Item -LiteralPath $output).LastWriteTimeUtc
    foreach ($path in $inputs) {
        if ((Get-Item -LiteralPath $path).LastWriteTimeUtc -gt $time) { return $true }
    }
    return $false
}

$stamp = '.venv\secknow-ready'
$needsSetup = -not (Test-Path -LiteralPath $python)
if (-not $needsSetup -and -not (Test-Path -LiteralPath $stamp)) {
    & $python -B -c 'from secknow.api.app import create_app'
    $needsSetup = $LASTEXITCODE -ne 0
    if (-not $needsSetup) { New-Item -Path $stamp -ItemType File -Force | Out-Null }
}
if ($needsSetup -or (Test-NewerFile $stamp @('pyproject.toml','uv.lock'))) {
    $uv = Get-SetupCommand 'uv.exe' 'astral-sh.uv'
    Write-Host 'Preparing Python dependencies...'
    & $uv sync --frozen --inexact --no-dev --extra ocr --python 3.11
    if ($LASTEXITCODE -ne 0) { throw 'Python setup failed. Check your connection and retry.' }
    New-Item -Path $stamp -ItemType File -Force | Out-Null
}
$inputs = @('frontend\index.html','frontend\vite.config.ts','frontend\package.json','frontend\package-lock.json')
$inputs += @(Get-ChildItem -LiteralPath 'frontend\src' -File -Recurse | ForEach-Object FullName)
if (Test-NewerFile 'frontend\dist\index.html' $inputs) {
    $npm = Get-SetupCommand 'npm.cmd' 'OpenJS.NodeJS.LTS'
    if (Test-NewerFile 'frontend\node_modules\.package-lock.json' @('frontend\package-lock.json')) {
        & $npm --prefix frontend ci --ignore-scripts
        if ($LASTEXITCODE -ne 0) { throw 'Frontend setup failed.' }
    }
    & $npm --prefix frontend run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed. Use Node.js 22.12+.' }
}
$port = & $python -B -c 'from secknow.config import get_settings; print(get_settings().port)'
if ($LASTEXITCODE -ne 0) { throw 'Cannot read SecKnow configuration.' }
$url = "http://127.0.0.1:$port"
if ($Check) { Write-Host "Ready: $url"; exit 0 }
function Test-SecKnowReady {
    try {
        $api = Invoke-RestMethod -Uri "$url/api/openapi.json" -TimeoutSec 2
        return $api.info.title -eq 'SecKnow'
    } catch { return $false }
}
if (Test-SecKnowReady) {
    if (-not $NoBrowser) { Start-Process -FilePath $url }
    Write-Host "Already running at $url"
    exit 0
}
$env:SECKNOW_LAUNCH_ID = [guid]::NewGuid().ToString('N')
New-Item -ItemType Directory -Force -Path 'run','logs' | Out-Null
$server = Start-Process -FilePath $python -ArgumentList @('-B','-m','secknow.main') -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardError (Join-Path $root 'logs\launcher.log') -RedirectStandardOutput (Join-Path $root 'logs\launcher.out')
for ($attempt = 0; $attempt -lt 60; $attempt++) {
    if ($server.HasExited) { throw "SecKnow exited. Check port $port and logs." }
    if (Test-SecKnowReady) {
        @{ api = $server.Id; worker = $null; launch = $env:SECKNOW_LAUNCH_ID } | ConvertTo-Json | Set-Content -LiteralPath 'run\processes.json' -Encoding UTF8
        if (-not $NoBrowser) { Start-Process -FilePath $url }
        Write-Host "SecKnow is running at $url"
        exit 0
    }
    Start-Sleep -Milliseconds 500
}
New-Item -Path "run\$env:SECKNOW_LAUNCH_ID.stop" -ItemType File -Force | Out-Null
throw 'Startup timed out. Check the port and logs\launcher.log.'
