"""One training loop for every neural model (blueprint 7.3, 11.7, 16.7).

Loss: masked MAE on de-normalised mph. Adam, StepLR(step 5, gamma 0.7), gradient clipping 5, early stopping
(patience on validation masked MAE averaged over the 12 steps). A checkpoint is written every epoch, so an
interrupted run resumes exactly (model, optimiser, scheduler, RNG states, counters). The test split is touched
only by `evaluate_test`, which the experiment runner calls once per final configuration.

Usage (single run): python -m src.training.train --dataset metr_la --model stgcn --seed 0 [--lr 1e-3 --batch 64 ...]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from src import CHECKPOINTS, PROC, RESULTS
from src.data.windows import TrafficData
from src.graph.adjacency import build_graph
from src.models.gwnet import GraphWaveNet
from src.models.patchstg import PatchSTG
from src.models.rnn_baselines import SharedRNN
from src.models.staeformer import STAEformer
from src.models.staeformer_film import STAEformerFiLM
from src.models.stgcn import STGCN
from src.models.stid import STID
from src.training.metrics import masked_mae, masked_metrics
from src.training.results import append_rows, save_predictions, write_json

DEFAULTS = {"lr": 1e-3, "batch": 64, "dropout": 0.0, "max_epochs": 100, "patience": 10, "weight_decay": 0.0,
            "hidden": 64, "layers": 2, "emb": 0, "K": 3, "kt": 3, "gate": "glu", "channels": [64, 16, 64], "backend": "dense",
            "identity_graph": False, "inputs": ["speed", "tod"], "clip": 5.0, "step_size": 5, "gamma": 0.7,
            "embed_dim": 32, "node_dim": 32, "temp_dim": 32, "num_layers": 3,
            "residual_channels": 32, "dilation_channels": 32, "skip_channels": 128, "end_channels": 256, "apt_dim": 10,
            "input_dim": 24, "tod_dim": 24, "dow_dim": 24, "adp_dim": 80, "ffn_dim": 256, "num_heads": 4,
            "d_model": 64, "tree_depth": 4, "inc_dim": 32, "steps_per_day": 288, "amp": False, "save_val_pred": False}

GRAPH_MODELS = ("stgcn", "gwnet", "patchstg")
ALL_MODELS = ("lstm", "gru", "stgcn", "stid", "gwnet", "staeformer", "staeformer_film", "patchstg")


def run_name(cfg: dict) -> str:
    m = cfg["model"]
    if m == "stgcn":
        keys = ["lr", "batch", "dropout", "K", "kt", "gate"]
    elif m in ("lstm", "gru"):
        keys = ["lr", "batch", "dropout", "hidden"]
        if cfg.get("emb"):  # only when used, so every earlier run name is unchanged
            keys.append("emb")
    elif m == "stid":
        keys = ["lr", "batch", "dropout", "embed_dim", "num_layers"]
    elif m == "gwnet":
        keys = ["lr", "batch", "dropout", "residual_channels", "apt_dim", "K"]
    elif m == "staeformer":
        keys = ["lr", "batch", "dropout", "adp_dim", "num_layers"]
    elif m == "staeformer_film":
        keys = ["lr", "batch", "dropout", "adp_dim", "num_layers", "inc_dim"]
    elif m == "patchstg":
        keys = ["lr", "batch", "dropout", "d_model", "tree_depth", "num_layers"]
    else:
        raise ValueError(m)
    tag = "_".join(f"{k}{cfg[k]}" for k in keys)
    extra = ("_noadj" if cfg.get("identity_graph") else "") + ("" if cfg["inputs"] == ["speed", "tod"] else "_" + "-".join(cfg["inputs"]))
    prefix = f"{cfg['tag']}_" if cfg.get("tag") else ""
    return f"{prefix}{m}_{tag}{extra}_s{cfg['seed']}"


def build_model(cfg: dict, data: TrafficData, graph: dict | None = None) -> torch.nn.Module:
    m = cfg["model"]
    if m in ("lstm", "gru"):
        return SharedRNN(data.C, cfg["hidden"], cfg["layers"], m, 12, cfg["dropout"], data.N, cfg.get("emb", 0))
    if m == "stgcn":
        return STGCN(data.N, data.C, 12, 12, cfg["channels"], cfg["kt"], cfg["K"], cfg["gate"], cfg["dropout"], cfg["backend"])
    spd = int(cfg.get("steps_per_day", 288))
    ch_spec = getattr(data, "channels", None) or cfg.get("inputs")
    if m == "stid":
        return STID(data.N, data.C, 12, 12, cfg["embed_dim"], cfg["node_dim"], cfg["temp_dim"], cfg["num_layers"], cfg["dropout"], steps_per_day=spd, channels=ch_spec)
    if m == "gwnet":
        return GraphWaveNet(
            data.N, data.C, 12, 12,
            residual_channels=cfg["residual_channels"], dilation_channels=cfg["dilation_channels"],
            skip_channels=cfg["skip_channels"], end_channels=cfg["end_channels"],
            apt_dim=cfg["apt_dim"], K=cfg["K"], dropout=cfg["dropout"],
        )
    if m == "staeformer":
        return STAEformer(
            data.N, data.C, 12, 12,
            input_dim=cfg["input_dim"], tod_dim=cfg["tod_dim"], dow_dim=cfg["dow_dim"],
            adp_dim=cfg["adp_dim"], ffn_dim=cfg["ffn_dim"], num_heads=cfg["num_heads"],
            num_layers=cfg["num_layers"], dropout=cfg["dropout"], steps_per_day=spd, channels=ch_spec,
        )
    if m == "staeformer_film":
        return STAEformerFiLM(
            data.N, data.C, 12, 12,
            input_dim=cfg["input_dim"], tod_dim=cfg["tod_dim"], dow_dim=cfg["dow_dim"],
            adp_dim=cfg["adp_dim"], ffn_dim=cfg["ffn_dim"], num_heads=cfg["num_heads"],
            num_layers=cfg["num_layers"], inc_dim=cfg["inc_dim"], dropout=cfg["dropout"], steps_per_day=spd, channels=ch_spec,
        )
    if m == "patchstg":
        coords = graph.get("coords") if graph is not None else None
        return PatchSTG(
            data.N, data.C, 12, 12,
            d_model=cfg["d_model"], node_dim=cfg["node_dim"], temp_dim=cfg["temp_dim"],
            tree_depth=cfg["tree_depth"], num_heads=cfg["num_heads"], num_layers=cfg["num_layers"],
            dropout=cfg["dropout"], coords=coords, steps_per_day=spd, channels=ch_spec,
        )
    raise ValueError(m)


def seed_all(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.inference_mode()
def predict(model, data: TrafficData, graph, split: str, batch: int = 64) -> np.ndarray:
    model.eval()
    a = torch.as_tensor(data.anchors[split], device=data.device)
    out = []
    for i in range(0, len(a), batch):
        x, _, _ = data.batch(a[i:i + batch])
        out.append((model(x, graph) * data.std + data.mean).float().cpu())
    return torch.cat(out).numpy()


@torch.inference_mode()
def val_mae(model, data, graph, batch=64, amp_dtype=None) -> float:
    model.eval()
    a = torch.as_tensor(data.anchors["val"], device=data.device)
    se, n = 0.0, 0.0
    use_amp = amp_dtype is not None and data.device == "cuda"
    for i in range(0, len(a), batch):
        x, y, m = data.batch(a[i:i + batch])
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pred = model(x, graph)
            yh = pred.float() * data.std + data.mean
        else:
            yh = model(x, graph) * data.std + data.mean
        se += float((torch.abs(yh - y) * m).sum()); n += float(m.sum())
    return se / n


def train(cfg: dict, data: TrafficData | None = None, log=print) -> Path:
    cfg = {**DEFAULTS, **cfg}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = data or TrafficData(cfg["dataset"], tuple(cfg["inputs"]), dev)
    rd = CHECKPOINTS / cfg["dataset"] / run_name(cfg)
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "done.json").exists():
        log(f"skip (done): {rd.name}")
        return rd
    if dev == "cuda":  # release cached blocks from previous runs in this process (4 GB GPU)
        import gc
        gc.collect(); torch.cuda.empty_cache()
    seed_all(cfg["seed"])
    graph = build_graph(cfg["dataset"], cfg["K"], cfg["identity_graph"], dev) if cfg["model"] in GRAPH_MODELS else None
    model = build_model(cfg, data, graph).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg["step_size"], gamma=cfg["gamma"])
    use_amp = bool(cfg.get("amp", False) and dev == "cuda")
    if use_amp and torch.cuda.get_device_capability()[0] >= 8:
        try:
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        except TypeError:
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif use_amp:
        amp_dtype = torch.float16
    else:
        amp_dtype = None
    scaler = torch.amp.GradScaler("cuda") if (use_amp and amp_dtype == torch.float16) else None
    st = {"epoch": 0, "best_val": float("inf"), "best_epoch": -1, "bad": 0, "history": [], "train_seconds": 0.0}
    if (rd / "last.pt").exists():  # resume
        ck = torch.load(rd / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if scaler is not None and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        st = ck["state"]
        torch.set_rng_state(ck["rng_cpu"].cpu())
        if ck["rng_cuda"] is not None and dev == "cuda":
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        np.random.set_state(ck["rng_np"])
        if ck.get("rng_py") is not None:
            random.setstate(ck["rng_py"])
        log(f"resumed {rd.name} at epoch {st['epoch']}")
    n_params = sum(p.numel() for p in model.parameters())
    write_json(rd / "config.json", {**cfg, "params": n_params, "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"})
    tr = torch.as_tensor(data.anchors["train"], device=dev)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    while st["epoch"] < cfg["max_epochs"] and st["bad"] < cfg["patience"]:
        model.train()
        t0 = time.time()
        perm = tr[torch.randperm(len(tr), device=dev)]
        tot, cnt = 0.0, 0
        mb = int(cfg.get("micro_batch") or cfg["batch"])
        for i in range(0, len(perm), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            opt.zero_grad(set_to_none=True)
            if mb >= len(idx):
                x, y, m = data.batch(idx)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        pred = model(x, graph)
                    loss = masked_mae(pred.float() * data.std + data.mean, y, m)
                else:
                    loss = masked_mae(model(x, graph) * data.std + data.mean, y, m)
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                batch_loss = float(loss.detach())
            else:
                # Gradient accumulation over micro-batches: each chunk contributes sum|e|*m / (mask count of the
                # whole batch), so the accumulated gradient equals the full-batch masked-MAE gradient exactly.
                # Used only to fit the 4 GB GPU; it does not change the optimisation problem.
                n = data.m[idx[:, None] + data._out].sum().clamp_min(1)
                batch_loss = 0.0
                for j in range(0, len(idx), mb):
                    x, y, m = data.batch(idx[j:j + mb])
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            pred = model(x, graph)
                        part = ((pred.float() * data.std + data.mean - y).abs() * m).sum() / n
                    else:
                        part = ((model(x, graph) * data.std + data.mean - y).abs() * m).sum() / n
                    if scaler is not None:
                        scaler.scale(part).backward()
                    else:
                        part.backward()
                    batch_loss += float(part.detach())
            if scaler is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
                opt.step()
            tot += batch_loss; cnt += 1
        if dev == "cuda":
            torch.cuda.synchronize()
        sec = time.time() - t0
        sched.step()
        v = val_mae(model, data, graph, amp_dtype=amp_dtype)
        st["epoch"] += 1; st["train_seconds"] += sec
        st["history"].append({"epoch": st["epoch"], "train_mae": tot / cnt, "val_mae": v, "sec": round(sec, 2), "lr": opt.param_groups[0]["lr"]})
        if v < st["best_val"] - 1e-4:
            st["best_val"], st["best_epoch"], st["bad"] = v, st["epoch"], 0
            torch.save(model.state_dict(), rd / "best.pt")
        else:
            st["bad"] += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None, "state": st,
                    "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state() if dev == "cuda" else None,
                    "rng_np": np.random.get_state(), "rng_py": random.getstate()}, rd / "last.pt")
        log(f"{rd.name} ep {st['epoch']:3d} train {tot / cnt:.4f} val {v:.4f} ({sec:.1f}s)")
    peak = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
    write_json(rd / "done.json", {"best_val_mae": st["best_val"], "best_epoch": st["best_epoch"], "epochs": st["epoch"],
                                  "sec_per_epoch": st["train_seconds"] / max(1, st["epoch"]), "peak_gpu_mb": round(peak, 1),
                                  "params": n_params, "history": st["history"]})
    (rd / "last.pt").unlink(missing_ok=True)  # keep best.pt only
    return rd


def evaluate_test(rd: Path, data: TrafficData | None = None, model_label: str | None = None, config_label: str = "",
                  record: bool = True, save_val_pred: bool | None = None) -> dict:
    cfg = json.loads((rd / "config.json").read_text())
    done = json.loads((rd / "done.json").read_text())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = data or TrafficData(cfg["dataset"], tuple(cfg["inputs"]), dev)
    graph = build_graph(cfg["dataset"], cfg["K"], cfg["identity_graph"], dev) if cfg["model"] in GRAPH_MODELS else None
    model = build_model(cfg, data, graph).to(dev)
    model.load_state_dict(torch.load(rd / "best.pt", map_location=dev, weights_only=True))
    pred = predict(model, data, graph, "test")
    Y, M = data.targets("test")
    met = masked_metrics(pred, Y, M)
    if not record:  # smoke tests: nothing written to results/
        return met
    p = save_predictions(cfg["dataset"], rd.name, pred, data.anchors["test"])
    do_val = cfg.get("save_val_pred", False) if save_val_pred is None else save_val_pred
    if do_val:
        val_pred = predict(model, data, graph, "val")
        vd = RESULTS / "predictions_val" / cfg["dataset"]
        vd.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(vd / f"{rd.name}.npz", y_hat=val_pred.astype(np.float32),
                            anchors=data.anchors["val"].astype(np.int64))
    info = {"params": done["params"], "epochs": done["epochs"], "best_epoch": done["best_epoch"],
            "sec_per_epoch": round(done["sec_per_epoch"], 2), "peak_gpu_mb": done["peak_gpu_mb"], "device": cfg["device"]}
    scaler_p = PROC / cfg["dataset"] / "scaler.json"
    step_min = int(json.loads(scaler_p.read_text()).get("step_min", 5)) if scaler_p.exists() else 5
    append_rows(cfg["dataset"], model_label or cfg["model"].upper(), config_label or rd.name, cfg["seed"], "test", met, p, info, step_min=step_min)
    write_json(rd / "test_metrics.json", met)
    return met


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True, choices=list(ALL_MODELS))
    ap.add_argument("--seed", type=int, default=0)
    for k in ("lr", "dropout"):
        ap.add_argument(f"--{k}", type=float)
    for k in ("batch", "max_epochs", "patience"):
        ap.add_argument(f"--{k.replace('_', '-')}", dest=k, type=int)
    ap.add_argument("--test", action="store_true", help="evaluate on the test split after training")
    a = vars(ap.parse_args())
    test = a.pop("test")
    rd = train({k: v for k, v in a.items() if v is not None})
    if test:
        print(evaluate_test(rd))
