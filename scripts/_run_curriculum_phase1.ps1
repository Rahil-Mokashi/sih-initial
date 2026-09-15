$ErrorActionPreference = 'Continue'
Set-Location 'D:\sih26143-oil-spill-attribution'
$python = 'D:\sih26143-oil-spill-attribution\venv\Scripts\python.exe'
$queueLog = 'logs\curriculum_queue.log'

Add-Content $queueLog "[$(Get-Date -Format o)] curriculum phase1 started"
& $python -u train.py --config configs/_scratch_exp01a_curriculum_phase1.yaml *> logs\_scratch_exp01a_curriculum_phase1.log
$code = $LASTEXITCODE
Add-Content $queueLog "[$(Get-Date -Format o)] phase1 exited with code $code"
