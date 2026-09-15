$ErrorActionPreference = 'Continue'
Set-Location 'D:\sih26143-oil-spill-attribution'
$python = 'D:\sih26143-oil-spill-attribution\venv\Scripts\python.exe'
$queueLog = 'logs\curriculum_queue.log'
$phase1Log = 'logs\curriculum_queue.log'

Add-Content $queueLog "[$(Get-Date -Format o)] phase2 watcher waiting for phase1 to exit cleanly..."

while ($true) {
    if (Test-Path $phase1Log) {
        $match = Select-String -Path $phase1Log -Pattern 'phase1 exited with code (\d+)' | Select-Object -Last 1
        if ($match) {
            $exitCode = $match.Matches[0].Groups[1].Value
            break
        }
    }
    Start-Sleep -Seconds 30
}

Add-Content $queueLog "[$(Get-Date -Format o)] phase1 exited with code $exitCode (seen by phase2 watcher)"

if ($exitCode -eq '0') {
    Add-Content $queueLog "[$(Get-Date -Format o)] launching curriculum phase2"
    & $python -u train.py --config configs/_scratch_exp01a_curriculum_phase2.yaml *> logs\_scratch_exp01a_curriculum_phase2.log
    $code = $LASTEXITCODE
    Add-Content $queueLog "[$(Get-Date -Format o)] phase2 exited with code $code"
} else {
    Add-Content $queueLog "[$(Get-Date -Format o)] phase2 NOT started -- phase1 did not exit cleanly (code $exitCode)"
}
