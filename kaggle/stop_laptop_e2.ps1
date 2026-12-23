# Added 2026-11-19: PeMS-BAY seeds 3-9 (all models) run on Kaggle, so the laptop queue must not start E2.
# Waits until the queue launches "run_experiment experiments/E2_pems_bay.yaml" (after METR-LA finishes), stops that
# one process, and exits. METR-LA (E1) is never touched. The queue then runs make_tables and ends.
$log = Join-Path $PSScriptRoot "..\results\logs\stop_laptop_e2.log"
Add-Content $log "$(Get-Date -Format s) watcher started"
while ($true) {
    $p = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
         Where-Object { $_.CommandLine -match 'run_experiment' -and $_.CommandLine -match 'E2_pems_bay\.yaml' }
    if ($p) {
        foreach ($x in $p) {
            Stop-Process -Id $x.ProcessId -Force
            Add-Content $log "$(Get-Date -Format s) stopped laptop E2 process $($x.ProcessId): $($x.CommandLine)"
        }
        break
    }
    Start-Sleep -Seconds 20
}
