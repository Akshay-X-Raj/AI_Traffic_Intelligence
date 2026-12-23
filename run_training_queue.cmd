@echo off
rem Training queue for experiments E1 (METR-LA) and E2 (PeMS-BAY). Safe to re-run at any time:
rem finished runs are skipped and an interrupted run resumes from its last epoch checkpoint.
rem Progress: results\logs\E1_metr_la.log and results\logs\E2_pems_bay.log ; tables: python -m src.training.make_tables
cd /d "%~dp0"
".venv\Scripts\python.exe" -m src.training.run_experiment experiments/E1_metr_la.yaml >> results\logs\queue_stdout.log 2>&1
".venv\Scripts\python.exe" -m src.training.run_experiment experiments/E2_pems_bay.yaml >> results\logs\queue_stdout.log 2>&1
".venv\Scripts\python.exe" -m src.training.make_tables >> results\logs\queue_stdout.log 2>&1
