@echo off
rem Experiment E3 (METR-LA architecture ablation, blueprint 19.4): 5 variants x seeds 0-2 on the laptop GPU (same
rem hardware as E1). Safe to re-run: finished runs are skipped, an interrupted run resumes from its last epoch.
rem Progress: results\logs\E3_*.log ; evaluation: python -m src.training.ablation_eval
cd /d "%~dp0"
for %%v in (noadj kt1 gtu K2 notod) do (
  ".venv\Scripts\python.exe" -m src.training.run_experiment experiments/E3_%%v.yaml --stage all >> results\logs\queue_stdout.log 2>&1
)
echo E3 queue finished %date% %time% >> results\logs\queue_stdout.log
