"""Plan-based Kaggle runner (improvement rounds, from 27 Nov 2026). Every package carries its own job list in
kaggle/plan.json, so every notebook runs the same single cell:

    !python "$(find /kaggle/input -name kaggle_jobs.py | head -1)"

1. Finds the uploaded project under /kaggle/input and copies it to /kaggle/working/proj (writable).
2. Starts one worker per GPU. Each worker runs its jobs from the plan one after another; a job is one training run
   (experiment YAML restricted to one grid point and one seed) and, for stage "all", its single test evaluation.
3. Time guard: Kaggle stops a session after 12 h and then nothing is saved. A worker does not start a job that is
   not expected to finish by START_LIMIT_H; at HARD_LIMIT_H every worker is stopped. Unstarted or stopped jobs are
   listed in the manifest and go into the next round. Completed runs are never lost.
4. Zips the new runs (best.pt, config.json, done.json, test_metrics.json), predictions, result rows, logs and a
   manifest into /kaggle/working/kaggle_results.zip. The copied datasets are deleted afterwards.

Local smoke test (CPU, tiny data, nothing written to the real project):
    SMOKE=1 KAGGLE_INPUT=<dir holding the unzipped package> KAGGLE_WORKING=<empty dir> python kaggle/kaggle_jobs.py
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

START_LIMIT_H = 10.75   # no job starts unless its estimate (x 1.25) ends before this
HARD_LIMIT_H = 11.25    # everything is stopped here, leaving time to write the zip
SMOKE = os.environ.get("SMOKE") == "1"
INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
WORKING = Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
work = WORKING / "proj"


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def job_name(j: dict) -> str:
    pt = "_".join(f"{k}{v}" for k, v in j["point"].items())
    return f"{Path(j['exp']).stem}_{j['model']}_{pt}_s{'-'.join(map(str, j['seeds']))}"


def read_status(gpu: int) -> list:
    f = WORKING / f"status_gpu{gpu}.json"
    return json.loads(f.read_text()) if f.exists() else []


def write_job_yaml(j: dict) -> Path:
    """Copy of the experiment YAML restricted to one grid point and the job's seeds (tune_seed = first seed)."""
    import yaml
    y = yaml.safe_load(open(j["exp"], encoding="utf-8"))
    y["grid"] = {k: [v] for k, v in j["point"].items()}
    y["seeds"], y["tune_seed"] = j["seeds"], j["seeds"][0]
    y["models"] = {j["model"]: y["models"][j["model"]]}
    if SMOKE:
        y["training"] = {**y.get("training", {}), "max_epochs": 1}
    p = Path("kaggle/_jobs") / f"{job_name(j)}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(y), encoding="utf-8")
    return p


def worker(gpu: int, t0: float) -> None:
    plan = json.loads(Path("kaggle/plan.json").read_text())
    jobs = plan["gpus"][gpu]
    status = []
    st_path = WORKING / f"status_gpu{gpu}.json"
    for i, j in enumerate(jobs):
        name = job_name(j)
        elapsed_h = (time.time() - t0) / 3600
        if elapsed_h + j.get("guard", 1.25) * j["est_min"] / 60 > START_LIMIT_H:   # guard 1.1 for measured run times
            status.append({"job": name, "state": "not started (time limit)", **j})
            st_path.write_text(json.dumps(status, indent=1))
            continue
        say(f"GPU {gpu}: job {i + 1}/{len(jobs)} {name} (estimate {j['est_min']} min)")
        y = write_job_yaml(j)
        ts = time.time()
        r = subprocess.run([sys.executable, "-m", "src.training.run_experiment", str(y), "--stage", j["stage"],
                            "--models", j["model"]])
        state = "done" if r.returncode == 0 else f"FAILED (exit {r.returncode})"
        status.append({"job": name, "state": state, "minutes": round((time.time() - ts) / 60, 1), **j})
        st_path.write_text(json.dumps(status, indent=1))
        say(f"GPU {gpu}: {name} {state} after {(time.time() - ts) / 60:.0f} min")


def main() -> None:
    if SMOKE:
        os.environ.setdefault("TRAFFIC_SMOKE_ANCHORS", "64")
    src_root = next(p.parent.parent for p in INPUT.rglob("src/__init__.py"))
    if not work.exists():
        shutil.copytree(src_root, work)
    os.chdir(work)
    plan = json.loads(Path("kaggle/plan.json").read_text())
    import torch
    n_gpu = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(n_gpu)]
    say(f"Package {plan['package']} (round {plan['round']}): {sum(map(len, plan['gpus']))} jobs; GPUs found: {n_gpu} {names}")
    if n_gpu < 2 and not SMOKE:
        sys.exit("\n*** STOP: this package needs 2 GPUs. In the right-hand panel open 'Session options', set "
                 "'Accelerator' to 'GPU T4 x2', then run the cell again. ***\n")
    t0 = time.time()
    procs = []
    for g in range(len(plan["gpus"])):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g) if n_gpu else "", **({} if SMOKE else {"TRAFFIC_REQUIRE_GPU": "1"})}
        out = open(WORKING / f"train_gpu{g}.out", "w")
        procs.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", str(g), str(t0)],
                                      env=env, stdout=out, stderr=subprocess.STDOUT))
        say(f"started worker for GPU {g} ({len(plan['gpus'][g])} jobs); its log: train_gpu{g}.out")
    say("Training is running. You can close this browser tab now if you used 'Save & Run All'.")
    while any(p.poll() is None for p in procs):
        time.sleep(5 if SMOKE else 600)
        h = (time.time() - t0) / 3600
        done = sum(s["state"] == "done" for g in range(len(procs)) for s in read_status(g))
        say(f"[{h:.1f} h] jobs finished so far: {done} of {sum(map(len, plan['gpus']))}")
        if h > HARD_LIMIT_H:
            say("time limit reached: stopping the remaining training so the results can be saved")
            for p in procs:
                p.terminate()
            break
    for p in procs:
        p.wait()
    write_zip(plan, t0, names)


def write_zip(plan: dict, t0: float, gpu_names: list) -> None:
    statuses = [s for g in range(len(plan["gpus"])) for s in read_status(g)]
    started = {s["job"] for s in statuses}
    for g, jobs in enumerate(plan["gpus"]):  # jobs a stopped worker never reached
        statuses += [{"job": job_name(j), "state": "not started (stopped)", **j} for j in jobs if job_name(j) not in started]
    manifest = {"package": plan["package"], "round": plan["round"], "gpus": gpu_names, "smoke": SMOKE,
                "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
                "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "jobs": statuses}
    zp = WORKING / "kaggle_results.zip"
    new = lambda p: p.stat().st_mtime > t0
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("kaggle_logs/manifest.json", json.dumps(manifest, indent=1))
        for ds in ("metr_la", "pems_bay"):
            for d in sorted(Path("models", ds).glob("*")) if Path("models", ds).exists() else []:
                if d.is_dir() and (d / "done.json").exists() and new(d / "done.json"):
                    for f in d.iterdir():
                        if f.name != "last.pt":
                            z.write(f, f.as_posix())
            for f in sorted(Path("results/predictions", ds).glob("*.npz")) if Path("results/predictions", ds).exists() else []:
                if new(f):
                    z.write(f, f.as_posix())
        for f in [Path("results/forecasting_results.csv"), *sorted(Path("results/logs").glob("X*.log")),
                  *sorted(Path("results/selection").glob("X*.json"))]:
            if f.exists() and new(f):
                z.write(f, f.as_posix())
        for f in sorted(WORKING.glob("train_gpu*.out")):
            z.write(f, f"kaggle_logs/{f.name}")
    shutil.rmtree(work / "datasets", ignore_errors=True)
    n_done = sum(s["state"] == "done" for s in statuses)
    say(f"wrote {zp} ({zp.stat().st_size / 1e6:.1f} MB): {n_done} of {len(statuses)} jobs done")
    bad = [s["job"] for s in statuses if s["state"] != "done"]
    if bad:
        say("not finished (they will go into the next round): " + ", ".join(bad))
    say("ALL DONE. Download kaggle_results.zip from the Output section and send it to Aryan.")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        os.chdir(work)
        sys.path.insert(0, str(work))
        worker(int(sys.argv[2]), float(sys.argv[3]))
    else:
        main()
