$ErrorActionPreference = 'Continue'
Set-Location 'D:\sih26143-oil-spill-attribution'
$python = 'D:\sih26143-oil-spill-attribution\venv\Scripts\python.exe'
$queueLog = 'logs\biasinit_queue.log'

Add-Content $queueLog "[$(Get-Date -Format o)] biasinit run started"
& $python -u train.py --config configs/_scratch_exp01a_biasinit.yaml *> logs\_scratch_exp01a_biasinit.log
$code = $LASTEXITCODE
Add-Content $queueLog "[$(Get-Date -Format o)] biasinit run exited with code $code"
