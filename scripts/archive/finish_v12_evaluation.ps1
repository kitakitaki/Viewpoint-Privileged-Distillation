param([Parameter(Mandatory=$true)][int]$TrainingPid)

$ErrorActionPreference = 'Stop'
$python = 'D:\Ananconda\envs\sdc-depth\python.exe'
Set-Location (Split-Path $PSScriptRoot -Parent)

function Run-Python([string[]]$Arguments) {
    & $python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $($Arguments[0])" }
}

# The audit below requires all nine final checkpoints. A stopped or failed
# trainer cannot bypass the validation gate by merely ending this wait.
while (Get-Process -Id $TrainingPid -ErrorAction SilentlyContinue) {
    Start-Sleep -Seconds 20
}
Run-Python @('scripts/evaluate_reprojected_real_v12.py', '--diagnostics')
$decision = Get-Content -LiteralPath 'runs/reprojected_real_v12/confirmation_validation.json' -Raw -Encoding UTF8 | ConvertFrom-Json
Run-Python @('scripts/analyze_reprojected_real_v12.py')
if (-not $decision.proceed_to_fresh_evaluation) {
    'Validation gate did not pass; evaluation stopped with all fresh conditions unscored.'
    exit
}
Run-Python @('scripts/export_fusion_v12.py', '--seeds', '7', '123', '--device', 'cpu')
Run-Python @('scripts/evaluate_full_v12.py', 'frames')
Run-Python @('scripts/evaluate_full_v12.py', 'predicted')
Run-Python @('scripts/evaluate_kitti_v12.py')
Run-Python @('scripts/evaluate_real_shape_v12.py')
'V12_EVALUATION_PIPELINE_COMPLETE'
