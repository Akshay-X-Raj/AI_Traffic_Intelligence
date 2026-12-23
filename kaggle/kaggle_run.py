"""Kaggle runner for the remaining PeMS-BAY GRU / LSTM seeds (3-9). Run in a Kaggle notebook cell:

    !python /kaggle/input/<dataset-slug>/kaggle/kaggle_run.py          # GRU + LSTM seeds 3-9
    !python /kaggle/input/<dataset-slug>/kaggle/kaggle_run.py stgcn    # STGCN seeds 3-9
    !python "$(find /kaggle/input -name kaggle_run.py | head -1)" inc1  # E4/E5 notebook 1 (package: make_package_inc.py)
    !python "$(find /kaggle/input -name kaggle_run.py | head -1)" inc2  # E4/E5 notebook 2
    !python "$(find /kaggle/input -name kaggle_run.py | head -1)" wx    # E6 weather (package: make_package_wx.py)

1. Finds the uploaded project under /kaggle/input and copies it to /kaggle/working/proj (writable).
2. Starts one training process per GPU: GRU on GPU 0 and LSTM on GPU 1, or STGCN seeds 3-6 on GPU 0 and 7-9 on
   GPU 1 (one after another if only one GPU).
3. Waits, then zips the new runs, predictions, result rows and logs into /kaggle/working/kaggle_results.zip.
   Large checkpoints (last.pt) are left out; best.pt is kept. The copied dataset is deleted afterwards.
"""
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

src_root = next(p.parent.parent for p in Path("/kaggle/input").rglob("src/__init__.py"))
work = Path("/kaggle/working/proj")
if not work.exists():
    shutil.copytree(src_root, work)
os.chdir(work)

import torch  # noqa: E402

n_gpu = torch.cuda.device_count()
print(f"project: {src_root} -> {work}; GPUs: {n_gpu} {[torch.cuda.get_device_name(i) for i in range(n_gpu)]}", flush=True)
if n_gpu == 0:
    sys.exit("No GPU. In the notebook's Session options set Accelerator to 'GPU T4 x2'.")

mode = sys.argv[1] if len(sys.argv) > 1 else "rnn"


def seed_job(exp: str, seeds: list[int]) -> str:
    """Copy of experiments/<exp>.yaml restricted to some seeds (tune_seed = first seed, so no seed is trained twice
    across GPUs; the grid is a single point, so 'tuning' is just that seed's run). Returns the new path."""
    import yaml as _yaml
    y = _yaml.safe_load(open(f"experiments/{exp}.yaml", encoding="utf-8"))
    y.update(seeds=seeds, tune_seed=seeds[0])
    p = Path(f"kaggle/_{exp}_s{''.join(map(str, seeds))}.yaml")
    p.write_text(_yaml.safe_dump(y), encoding="utf-8")
    return str(p)


if mode == "stgcn":   # STGCN seeds 3-9 split over the two GPUs: part a = seeds 3-6, part b = seeds 7-9
    jobs = [("kaggle/E2_pems_bay_kaggle_stgcn_a.yaml", ["stgcn"]), ("kaggle/E2_pems_bay_kaggle_stgcn_b.yaml", ["stgcn"])]
elif mode == "inc1":  # E4/E5 notebook 1: GPU0 all nine channels (3 seeds); GPU1 flag only (3 seeds) + look-ahead seed 0
    jobs = [("CHAIN", [seed_job("E4_inc_full", [0, 1, 2])]),
            ("CHAIN", [seed_job("E4_inc_flag", [0, 1, 2]), seed_job("E5_inc_lookahead", [0])])]
elif mode == "inc2":  # E4/E5 notebook 2: GPU0 structured-only + look-ahead seed 1; GPU1 shuffled + look-ahead seed 2
    jobs = [("CHAIN", [seed_job("E5_inc_structured", [0, 1, 2]), seed_job("E5_inc_lookahead", [1])]),
            ("CHAIN", [seed_job("E5_inc_shuffled", [0, 1, 2]), seed_job("E5_inc_lookahead", [2])])]
elif mode == "wx":    # E6 weather ablation: GPU0 seeds 0 and 1, GPU1 seed 2
    jobs = [("CHAIN", [seed_job("E6_weather", [0, 1])]), ("CHAIN", [seed_job("E6_weather", [2])])]
else:                 # GRU on one GPU, LSTM on the other
    jobs = [("kaggle/E2_pems_bay_kaggle.yaml", ["gru"]), ("kaggle/E2_pems_bay_kaggle.yaml", ["lstm"])]
if n_gpu < 2:
    print("only one GPU: running the jobs one after another", flush=True)
procs = []
t_start = time.time()
for i, (yml, models) in enumerate(jobs):
    gpu = i % n_gpu
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    if yml == "CHAIN":   # several single-point experiments one after another on this GPU (--stage all = train + test)
        tag = f"gpu{gpu}_" + "+".join(Path(p).stem.lstrip("_") for p in models)
        c = ["bash", "-c", " ; ".join(f"{sys.executable} -m src.training.run_experiment {p} --stage all" for p in models)]
    else:
        tag = f"{'_'.join(models)}_{Path(yml).stem.rsplit('_', 1)[-1]}"
        c = [sys.executable, "-m", "src.training.run_experiment", yml, "--stage", "final", "--models", *models]
    out = open(f"/kaggle/working/train_{tag}.out", "w")
    if n_gpu < 2 and procs:
        procs[-1][1].wait()
    procs.append((tag, subprocess.Popen(c, env=env, stdout=out, stderr=subprocess.STDOUT)))
    print(f"started {tag} ({yml}) on GPU {gpu}", flush=True)

t0 = time.time()
while any(p.poll() is None for _, p in procs):
    time.sleep(600)
    tail = []
    for log in sorted(Path("results/logs").glob("E[2-6]_*.log")):
        if log.stat().st_mtime > t_start:
            tail += [f"{log.stem}: {l}" for l in log.read_text(encoding="utf-8").splitlines()[-1:]]
    print(f"[{(time.time() - t0) / 3600:.1f} h]", *tail, sep="\n  ", flush=True)
codes = {t: p.returncode for t, p in procs}
print("exit codes:", codes, flush=True)

zp = Path("/kaggle/working/kaggle_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    new = lambda p: p.stat().st_mtime > t_start   # only what this session created or changed
    for d in sorted(Path("models/pems_bay").iterdir()):
        if d.is_dir() and (d / "done.json").exists() and new(d / "done.json"):
            for f in d.iterdir():
                if f.name != "last.pt":
                    z.write(f, f.as_posix())
    for f in sorted(Path("results/predictions/pems_bay").glob("*.npz")):
        if new(f):
            z.write(f, f.as_posix())
    for f in [Path("results/forecasting_results.csv")] + sorted(Path("results/logs").glob("E[2-6]_*.log")):
        if f.exists() and new(f):
            z.write(f, f.as_posix())
    for f in Path("/kaggle/working").glob("train_*.out"):
        z.write(f, f"kaggle_logs/{f.name}")
shutil.rmtree(work / "datasets", ignore_errors=True)
print(f"wrote {zp} ({zp.stat().st_size / 1e6:.1f} MB)", flush=True)
if any(codes.values()):
    sys.exit(f"a training process failed: {codes}")
