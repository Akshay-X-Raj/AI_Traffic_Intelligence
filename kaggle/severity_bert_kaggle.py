"""BERT / DistilBERT severity classifier (blueprint 10.7) for a Kaggle notebook with "GPU T4 x2" and Internet ON.

    !python "$(find /kaggle/input -name severity_bert_kaggle.py | head -1)" A     # DistilBERT s0 (GPU0) + BERT s0 (GPU1)
    !python "$(find /kaggle/input -name severity_bert_kaggle.py | head -1)" B     # BERT s1 (GPU0) + BERT s2 (GPU1)
    !SEV_SMOKE=1 python "$(find /kaggle/input -name severity_bert_kaggle.py | head -1)" --one distilbert-base-uncased 0
                                                                                  # 2-minute check before the real run

Data: train/val/test/test_masked.parquet made by src/nlp/severity_subsets.py (template-disjoint split, PeMS-BAY test
period held out; only the training subset has the majority class capped). Recipe (blueprint 10.7): max_length 64,
AdamW lr 2e-5, weight decay 0.01, linear warm-up 10 %, batch 32, 3 epochs, fp16, class-weighted cross-entropy
("balanced" weights from the training subset), best epoch by validation macro-F1. Outputs per run in
/kaggle/working/severity_out/<model>_s<seed>/: probs_{val,test,test_masked}.npz (class order Low, Medium, High),
metrics.json, history.json. The model weights are not saved (not needed for the report; can be added later).
At the end everything is zipped into /kaggle/working/severity_results_<mode>.zip.
"""
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

CLASSES = ["Low", "Medium", "High"]
JOBS = {"A": [("distilbert-base-uncased", 0), ("bert-base-uncased", 0)],
        "B": [("bert-base-uncased", 1), ("bert-base-uncased", 2)],
        "C": [("distilbert-base-uncased", 0)]}   # C: DistilBERT once more, also scoring bay_incidents.parquet (phase 4)


def find_data() -> Path:
    return next(Path("/kaggle/input").rglob("train.parquet")).parent


def macro_f1(y, p, k=3):
    import numpy as np

    f = []
    for c in range(k):
        tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum()); fn = int(((p != c) & (y == c)).sum())
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)), f


def train_one(model_name: str, seed: int, out_root: Path) -> None:
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed); np.random.seed(seed)
    data = find_data()
    sets = ["train", "val", "test", "test_masked"] + (["bay_incidents"] if (data / "bay_incidents.parquet").exists() else [])
    df = {s: pd.read_parquet(data / f"{s}.parquet") for s in sets}
    smoke = os.environ.get("SEV_SMOKE") == "1"  # quick end-to-end check: 2,000 rows per set, 1 epoch
    if smoke:
        df = {s: d.head(2000) for s, d in df.items()}
    lab = {c: i for i, c in enumerate(CLASSES)}
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = {s: tok(list(d["Description"]), truncation=True, max_length=64) for s, d in df.items()}
    ys = {s: np.array([lab[c] for c in d["label"]]) for s, d in df.items()}
    trunc = float(np.mean([len(x) >= 64 for x in enc["train"]["input_ids"]]))

    def batches(s, shuffle, bs):
        idx = np.random.permutation(len(ys[s])) if shuffle else np.arange(len(ys[s]))
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            b = tok.pad({"input_ids": [enc[s]["input_ids"][k] for k in j],
                         "attention_mask": [enc[s]["attention_mask"][k] for k in j]}, return_tensors="pt")
            yield {k: v.cuda() for k, v in b.items()}, torch.tensor(ys[s][j]).cuda()

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3, id2label=dict(enumerate(CLASSES)), label2id=lab).cuda()
    counts = np.bincount(ys["train"], minlength=3)
    weights = torch.tensor(len(ys["train"]) / (3 * np.maximum(counts, 1)), dtype=torch.float).cuda()
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    epochs, bs, lr = (1 if smoke else 3), 32, 2e-5
    if smoke:
        out_root = Path("/kaggle/working/smoke_out")
    steps = epochs * ((len(ys["train"]) + bs - 1) // bs)
    no_decay = ["bias", "LayerNorm.weight"]
    params = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)], "weight_decay": 0.01},
              {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")

    def predict(s):
        model.eval(); out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x, _ in batches(s, False, 256):
                out.append(torch.softmax(model(**x).logits.float(), -1).cpu().numpy())
        model.train()
        return np.concatenate(out)

    run = out_root / f"{model_name.split('-')[0]}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    hist, best, best_state = [], -1.0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        tot, n = 0.0, 0
        for x, y in batches("train", True, bs):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(**x).logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss) * len(y); n += len(y)
        pv = predict("val")
        f, _ = macro_f1(ys["val"], pv.argmax(1))
        hist.append({"epoch": ep, "train_loss": tot / n, "val_macro_f1": f, "minutes": (time.time() - t0) / 60})
        print(f"[{model_name} s{seed}] epoch {ep}: loss {tot / n:.4f} val macro-F1 {f:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if f > best:
            best = f
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            np.savez_compressed(run / "probs_val.npz", p=pv.astype("float32"), y=ys["val"])
    model.load_state_dict(best_state)
    res = {"model": model_name, "seed": seed, "best_epoch": int(max(hist, key=lambda h: h["val_macro_f1"])["epoch"]),
           "best_val_macro_f1": best, "train_rows": int(len(ys["train"])), "train_truncated_at_64_tokens": trunc,
           "gpu": torch.cuda.get_device_name(0), "recipe": {"lr": lr, "batch": bs, "epochs": epochs, "max_length": 64,
           "weight_decay": 0.01, "warmup": 0.1, "fp16": True, "class_weights": weights.tolist()}}
    for s in [x for x in ("test", "test_masked", "bay_incidents") if x in df]:
        p = predict(s)
        extra = {"ids": np.array(df[s]["ID"].astype(str))} if s == "bay_incidents" else {}
        np.savez_compressed(run / f"probs_{s}.npz", p=p.astype("float32"), y=ys[s], **extra)
        f, per = macro_f1(ys[s], p.argmax(1))
        res[s] = {"macro_f1": f, "f1_per_class": dict(zip(CLASSES, per)), "accuracy": float((p.argmax(1) == ys[s]).mean())}
    (run / "metrics.json").write_text(json.dumps(res, indent=2))
    (run / "history.json").write_text(json.dumps(hist, indent=2))
    print(f"[{model_name} s{seed}] TEST macro-F1 {res['test']['macro_f1']:.4f} masked {res['test_masked']['macro_f1']:.4f}", flush=True)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--one":  # child process: one run on its GPU
        train_one(sys.argv[2], int(sys.argv[3]), Path("/kaggle/working/severity_out"))
        return
    mode = sys.argv[1] if len(sys.argv) > 1 else "A"
    import torch

    n_gpu = torch.cuda.device_count()
    print(f"data: {find_data()}; GPUs: {n_gpu}; mode {mode}: {JOBS[mode]}", flush=True)
    if n_gpu == 0:
        sys.exit("No GPU: set Accelerator to 'GPU T4 x2' and Internet ON in the notebook settings.")
    procs = []
    for i, (m, s) in enumerate(JOBS[mode]):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i % n_gpu)}
        log = open(f"/kaggle/working/train_{m.split('-')[0]}_s{s}.out", "w")
        if n_gpu < 2 and procs:
            procs[-1].wait()
        procs.append(subprocess.Popen([sys.executable, __file__, "--one", m, str(s)], env=env, stdout=log, stderr=subprocess.STDOUT))
        print(f"started {m} seed {s} on GPU {i % n_gpu}", flush=True)
    t0 = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(120)
        for f in sorted(Path("/kaggle/working").glob("train_*.out")):
            lines = [l for l in f.read_text().splitlines() if l.startswith("[")]
            print(f"[{(time.time() - t0) / 60:.0f} min] {f.name}: {lines[-1] if lines else 'starting'}", flush=True)
    codes = [p.returncode for p in procs]
    zp = Path(f"/kaggle/working/severity_results_{mode}.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in Path("/kaggle/working/severity_out").rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to("/kaggle/working").as_posix())
        for f in Path("/kaggle/working").glob("train_*.out"):
            z.write(f, f"logs/{f.name}")
    print(f"exit codes {codes}; wrote {zp} ({zp.stat().st_size / 1e6:.1f} MB)", flush=True)
    if any(codes):
        sys.exit(f"a run failed: {codes}")


if __name__ == "__main__":
    main()
