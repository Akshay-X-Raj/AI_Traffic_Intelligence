"""Train leak-free transformer severity classifiers (Phase 3): DeBERTa-v3-small (10 seeds), DistilBERT, or BERT.

Lives under src/training/ (not src/nlp/) so src/nlp/__init__.py does not block PyTorch.
Lazily imports `torch` and `transformers` inside functions so CPU environments without `transformers` stay clean.

Precision rule (prevents DeBERTa-v3 FP16 NaN in disentangled attention):
  - CUDA with bf16 support (Colab L4 / A100): autocast(bfloat16), no GradScaler.
  - CUDA without bf16 and non-DeBERTa model (e.g., DistilBERT/BERT on T4): autocast(float16) + GradScaler.
  - DeBERTa on CUDA without bf16, or CPU: pure FP32.

    python -m src.training.severity_transformer --model deberta_v3_small --seeds 0 1 2 3 4 5 6 7 8 9
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["Low", "Medium", "High"]
MODEL_ALIASES = {
    "deberta_v3_small": "microsoft/deberta-v3-small",
    "distilbert_clean": "distilbert-base-uncased",
    "bert_clean": "bert-base-uncased",
}


def macro_f1(y: np.ndarray, p: np.ndarray, k: int = 3) -> tuple[float, list[float]]:
    f = []
    for c in range(k):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        f.append(0.0 if tp == 0 else 2.0 * tp / (2.0 * tp + fp + fn))
    return float(np.mean(f)), f


def resolve_precision(device_type: str, hf_id: str, bf16_supported: bool) -> str:
    if device_type != "cuda":
        return "fp32"
    if bf16_supported:
        return "bf16"
    if "deberta" in hf_id.lower():
        return "fp32"
    return "fp16"


def load_tokenizer(hf_id: str):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(hf_id)
    except Exception:
        return AutoTokenizer.from_pretrained(hf_id, use_fast=False)


def train_one_seed(
    model_alias: str,
    seed: int,
    data_dir: Path,
    out_dir: Path,
    max_length: int = 64,
    batch_size: int = 32,
    epochs: int = 3,
    lr: float = 2e-5,
    smoke: bool = False,
    overwrite: bool = False,
) -> Path:
    import torch
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    hf_id = MODEL_ALIASES[model_alias]
    run = out_dir / f"{model_alias}_s{seed}"
    if not overwrite and not smoke and (run / "metrics.json").exists() and (run / "probs_bay_incidents.npz").exists():
        print(f"skip (already exists): {run}", flush=True)
        return run

    sets = ("train", "val", "test", "test_masked", "bay_incidents")
    df = {s: pd.read_parquet(data_dir / f"{s}.parquet") for s in sets}
    bay_ids_set = set(df["bay_incidents"]["ID"].astype(str))
    assert len(set(df["train"]["ID"].astype(str)) & bay_ids_set) == 0, "PeMS-BAY incident leaked into train!"
    assert len(set(df["val"]["ID"].astype(str)) & bay_ids_set) == 0, "PeMS-BAY incident leaked into val!"

    if smoke:
        df = {s: d.head(512).reset_index(drop=True) for s, d in df.items()}
        epochs = 1

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8:
        try:
            bf16_ok = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            bf16_ok = bool(torch.cuda.is_bf16_supported())
    else:
        bf16_ok = False
    prec = resolve_precision(device.type, hf_id, bf16_ok)

    lab = {c: i for i, c in enumerate(CLASSES)}
    tok = load_tokenizer(hf_id)
    enc = {s: tok(list(d["Description"].fillna("").astype(str)), truncation=True, max_length=max_length) for s, d in df.items()}
    ys = {s: np.array([lab[c] for c in d["label"]], dtype=np.int64) for s, d in df.items()}
    trunc = float(np.mean([len(x) >= max_length for x in enc["train"]["input_ids"]]))

    def batches(s: str, shuffle: bool, bs: int):
        idx = np.random.permutation(len(ys[s])) if shuffle else np.arange(len(ys[s]))
        for i in range(0, len(idx), bs):
            j = idx[i : i + bs]
            b = tok.pad(
                {
                    "input_ids": [enc[s]["input_ids"][k] for k in j],
                    "attention_mask": [enc[s]["attention_mask"][k] for k in j],
                },
                return_tensors="pt",
            )
            yield {k: v.to(device) for k, v in b.items()}, torch.tensor(ys[s][j], device=device)

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            hf_id, num_labels=3, id2label=dict(enumerate(CLASSES)), label2id=lab,
            dtype=torch.float32, low_cpu_mem_usage=False,
        )
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(
            hf_id, num_labels=3, id2label=dict(enumerate(CLASSES)), label2id=lab,
            torch_dtype=torch.float32, low_cpu_mem_usage=False,
        )
    model = model.to(device)
    with torch.no_grad():
        for pname, p in model.named_parameters():
            if not torch.isfinite(p).all():
                print(f"[{model_alias} s{seed}] WARN: re-initializing non-finite param {pname}", flush=True)
                if p.ndim >= 2:
                    torch.nn.init.normal_(p, mean=0.0, std=0.02)
                else:
                    torch.nn.init.zeros_(p)
        bad_params = [pname for pname, p in model.named_parameters() if not torch.isfinite(p).all()]
        assert not bad_params, f"Non-finite parameters remain after init: {bad_params}"
    counts = np.bincount(ys["train"], minlength=3)
    weights = torch.tensor(len(ys["train"]) / (3.0 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    steps = epochs * ((len(ys["train"]) + batch_size - 1) // batch_size)
    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=lr, eps=1e-6)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), max(1, steps))
    scaler = torch.amp.GradScaler("cuda") if prec == "fp16" else None

    def predict(s: str) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad():
            for x, _ in batches(s, False, 256 if device.type == "cuda" else 64):
                if prec in ("bf16", "fp16"):
                    amp_dtype = torch.bfloat16 if prec == "bf16" else torch.float16
                    with torch.autocast("cuda", dtype=amp_dtype):
                        logits = model(**x).logits.float()
                else:
                    logits = model(**x).logits.float()
                out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        model.train()
        return np.concatenate(out, axis=0)

    run.mkdir(parents=True, exist_ok=True)
    hist, best, best_state = [], -1.0, None
    t0 = time.time()
    print(f"[{model_alias} s{seed}] device={device} precision={prec} rows={len(ys['train'])}", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in batches("train", True, batch_size):
            if prec in ("bf16", "fp16"):
                amp_dtype = torch.bfloat16 if prec == "bf16" else torch.float16
                with torch.autocast("cuda", dtype=amp_dtype):
                    loss = loss_fn(model(**x).logits.float(), y)
            else:
                loss = loss_fn(model(**x).logits.float(), y)
            if not np.isfinite(float(loss.detach().cpu())):
                raise RuntimeError(f"Non-finite loss in {model_alias} s{seed} epoch {ep}: {loss.item()}")
            if ep == 1 and n == 0:
                print(f"[{model_alias} s{seed}] ep 1 step 1 loss={float(loss.detach().cpu()):.4f}", flush=True)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            tot += float(loss.detach().cpu()) * len(y)
            n += len(y)
        pv = predict("val")
        f, _ = macro_f1(ys["val"], pv.argmax(1))
        hist.append({"epoch": ep, "train_loss": tot / max(1, n), "val_macro_f1": f, "minutes": (time.time() - t0) / 60})
        print(f"[{model_alias} s{seed}] ep {ep}/{epochs}: loss={tot / max(1, n):.4f} val_macro_f1={f:.4f} ({(time.time() - t0) / 60:.1f}m)", flush=True)
        if f > best:
            best = f
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            np.savez_compressed(run / "probs_val.npz", p=pv.astype("float32"), y=ys["val"])

    model.load_state_dict(best_state)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    res = {
        "model": hf_id,
        "alias": model_alias,
        "seed": seed,
        "best_epoch": int(max(hist, key=lambda h: h["val_macro_f1"])["epoch"]),
        "best_val_macro_f1": best,
        "train_rows": int(len(ys["train"])),
        "train_truncated_at_64_tokens": trunc,
        "bay_2017_excluded_from_train_val": True,
        "gpu": gpu_name,
        "precision": prec,
        "recipe": {
            "lr": lr,
            "batch": batch_size,
            "epochs": epochs,
            "max_length": max_length,
            "weight_decay": 0.01,
            "warmup": 0.1,
            "class_weights": weights.tolist(),
        },
    }
    for s in ("test", "test_masked", "bay_incidents"):
        p = predict(s)
        extra = {"ids": np.asarray(df[s]["ID"].astype(str).tolist(), dtype="U")} if s == "bay_incidents" else {}
        np.savez_compressed(run / f"probs_{s}.npz", p=p.astype("float32"), y=ys[s], **extra)
        f, per = macro_f1(ys[s], p.argmax(1))
        res[s] = {"macro_f1": f, "f1_per_class": dict(zip(CLASSES, per)), "accuracy": float((p.argmax(1) == ys[s]).mean())}
    (run / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (run / "history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    print(f"[{model_alias} s{seed}] TEST={res['test']['macro_f1']:.4f} MASKED={res['test_masked']['macro_f1']:.4f} BAY={res['bay_incidents']['macro_f1']:.4f}", flush=True)
    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODEL_ALIASES), default="deberta_v3_small")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--data-dir", type=Path, default=ROOT / "datasets" / "annotations" / "severity" / "bert")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "severity" / "bert")
    ap.add_argument("--max-length", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    for s in a.seeds:
        train_one_seed(
            a.model, s, a.data_dir, a.out_dir,
            max_length=a.max_length, batch_size=a.batch_size, epochs=a.epochs, lr=a.lr,
            smoke=a.smoke, overwrite=a.overwrite,
        )


if __name__ == "__main__":
    main()
