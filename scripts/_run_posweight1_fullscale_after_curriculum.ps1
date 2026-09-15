$ErrorActionPreference = 'Continue'
Set-Location 'D:\sih26143-oil-spill-attribution'
$python = 'D:\sih26143-oil-spill-attribution\venv\Scripts\python.exe'
$queueLog = 'logs\posweight1_fullscale_queue.log'
$curriculumLog = 'logs\curriculum_queue.log'

Add-Content $queueLog "[$(Get-Date -Format o)] waiting for curriculum phase2 to exit cleanly..."

while ($true) {
    if (Test-Path $curriculumLog) {
        $match = Select-String -Path $curriculumLog -Pattern 'phase2 exited with code (\d+)' | Select-Object -Last 1
        if ($match) {
            $exitCode = $match.Matches[0].Groups[1].Value
            break
        }
    }
    Start-Sleep -Seconds 30
}

Add-Content $queueLog "[$(Get-Date -Format o)] phase2 exited with code $exitCode"

if ($exitCode -eq '0') {
    Add-Content $queueLog "[$(Get-Date -Format o)] launching posweight1_fullscale run"
    & $python -u train.py --config configs/_scratch_exp01a_posweight1_fullscale.yaml *> logs\_scratch_exp01a_posweight1_fullscale.log
    $code = $LASTEXITCODE
    Add-Content $queueLog "[$(Get-Date -Format o)] posweight1_fullscale exited with code $code"
} else {
    Add-Content $queueLog "[$(Get-Date -Format o)] posweight1_fullscale NOT started -- phase2 did not exit cleanly (code $exitCode)"
}
