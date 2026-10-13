@echo off
REM Runs the whole pipeline year by year (smallest first). Safe to stop and restart:
REM finished folders are skipped. To stop cleanly, create an empty file "STOP" in the output folder.
call conda activate deepfaune-batch
cd /d %~dp0

python build_manifest.py
for %%Y in (2017 2021 2020 2019 2018 2024 2023) do (
    python run_pipeline.py --year %%Y
    python aggregate.py --year %%Y
)
python aggregate.py --all
pause
