$ErrorActionPreference = 'Continue'
Set-Location 'D:\sih26143-oil-spill-attribution'
$python = 'D:\sih26143-oil-spill-attribution\venv\Scripts\python.exe'
$queueLog = 'logs\posweight3_queue.log'
$biasinitLog = 'logs\biasinit_queue.log'

Add-Content $queueLog "[$(Get-Date -Format o)] waiting for biasinit run to exit cleanly..."

while ($true) {
    if (Test-Path $biasinitLog) {
        $match = Select-String -Path $biasinitLog -Pattern 'exited with code (\d+)' | Select-Object -Last 1
        if ($match) {
            $exitCode = $match.Matches[0].Groups[1].Value
            break
        }
    }
    Start-Sleep -Seconds 30
}

Add-Content $queueLog "[$(Get-Date -Format o)] biasinit exited with code $exitCode"

if ($exitCode -eq '0') {
    Add-Content $queueLog "[$(Get-Date -Format o)] launching posweight3 run"
    & $python -u train.py --config configs/_scratch_exp01a_posweight3.yaml *> logs\_scratch_exp01a_posweight3.log
    $code = $LASTEXITCODE
    Add-Content $queueLog "[$(Get-Date -Format o)] posweight3 run exited with code $code"
} else {
    Add-Content $queueLog "[$(Get-Date -Format o)] posweight3 NOT started -- biasinit did not exit cleanly (code $exitCode)"
}
