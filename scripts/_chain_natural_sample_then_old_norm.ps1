$ErrorActionPreference = 'Continue'
Set-Location 'D:\sih26143-oil-spill-attribution'
$python = 'D:\sih26143-oil-spill-attribution\venv\Scripts\python.exe'
$queueLog = 'logs\chain_queue.log'

Add-Content $queueLog "[$(Get-Date -Format o)] chain started: natural_sample -> old_norm"

& $python -u train.py --config configs/_scratch_exp01a_natural_sample.yaml *> logs\_scratch_exp01a_natural_sample.log
$code1 = $LASTEXITCODE
Add-Content $queueLog "[$(Get-Date -Format o)] natural_sample exited with code $code1"

if ($code1 -eq 0) {
    & $python -u train.py --config configs/_scratch_exp01a_old_norm.yaml *> logs\_scratch_exp01a_old_norm.log
    $code2 = $LASTEXITCODE
    Add-Content $queueLog "[$(Get-Date -Format o)] old_norm exited with code $code2"
} else {
    Add-Content $queueLog "[$(Get-Date -Format o)] old_norm NOT started -- natural_sample did not exit cleanly"
}

Add-Content $queueLog "[$(Get-Date -Format o)] chain finished"
