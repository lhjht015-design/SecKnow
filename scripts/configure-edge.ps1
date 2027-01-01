$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$engine = New-Object System.Windows.Forms.OpenFileDialog
$engine.Title = 'Select the trusted Edge0 inference engine'
$engine.Filter = 'Edge0|edge0-infer.exe'
if ($engine.ShowDialog() -ne 'OK') { exit 0 }
$model = New-Object System.Windows.Forms.OpenFileDialog
$model.Title = 'Select the model.json file inside edge0_35b_assets'
$model.Filter = 'Model|model.json'
if ($model.ShowDialog() -ne 'OK') { exit 0 }
$folder = Split-Path -Parent $model.FileName
foreach ($name in @('base.gguf','prerouter.gguf','lora.gguf','tokenizer.json')) {
    if (-not (Test-Path -LiteralPath (Join-Path $folder $name))) { throw "Missing $name" }
}
$runtime = Join-Path $root 'runtime'
New-Item -ItemType Directory -Force -Path $runtime | Out-Null
@{ executable = $engine.FileName; model = $folder } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runtime 'edge0.local.json') -Encoding UTF8
[System.Windows.Forms.MessageBox]::Show('Saved. Open SecKnow Settings to start Edge0.') | Out-Null
