[CmdletBinding()]
param(
    [switch]$KeepInfrastructure,
    [switch]$Portable
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$processFile = Join-Path $projectRoot "run\processes.json"

if (Test-Path $processFile -PathType Leaf) {
    $processes = Get-Content $processFile -Raw | ConvertFrom-Json
    if ($processes.launch -match '^[a-f0-9]{32}$') {
        $signal = Join-Path $projectRoot ("run\" + $processes.launch + ".stop")
        if (Get-Process -Id $processes.api -ErrorAction SilentlyContinue) {
            New-Item -Path $signal -ItemType File -Force | Out-Null
            Write-Host "Waiting for active tasks to finish..."
            for ($attempt = 0; $attempt -lt 180; $attempt++) {
                if (-not (Test-Path -LiteralPath $signal)) { break }
                Start-Sleep -Milliseconds 500
            }
            if (Test-Path -LiteralPath $signal) {
                throw 'Shutdown is still pending. Check the current indexing job and logs.'
            }
        }
        if ((Get-Content -LiteralPath $processFile -Raw | ConvertFrom-Json).launch -eq $processes.launch) {
            Remove-Item -LiteralPath $processFile
        }
        Write-Host "SecKnow has stopped. Your files and indexes are retained."
        exit 0
    }
    if ($Portable) { throw 'No instance managed by Start-SecKnow.cmd was found.' }
    foreach ($processId in @($processes.api, $processes.worker)) {
        if ($processId) {
            Stop-Process -Id $processId -ErrorAction SilentlyContinue
        }
    }
    Remove-Item $processFile -Force
}

if (-not $KeepInfrastructure) {
    $docker = Get-Command docker -ErrorAction SilentlyContinue
    if ($docker) {
        & docker compose --env-file (Join-Path $projectRoot ".env") -f (Join-Path $projectRoot "infra\compose.yml") down
        if ($LASTEXITCODE -ne 0) {
            throw "Docker infrastructure failed to stop cleanly."
        }
    }
}
Write-Host "SecKnow has stopped. Persistent data and Docker volumes were retained."
