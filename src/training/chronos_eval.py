"""Zero-shot evaluation of Chronos-Bolt time-series foundation model (Phase 2A).

Lazily imports `chronos` inside main() so the local environment without `chronos-forecasting` stays unaffected.
Designed to run on Colab Pro (L4/A100) or Kaggle GPU with chunk-level checkpointing for disconnect safety.

Outputs:
  results/predictions/<dataset>/chronos_bolt_small_ctx<L>_s0.npz     (y_hat, q10, q90, anchors)
  results/predictions_val/<dataset>/chronos_bolt_small_ctx<L>_s0.npz (y_hat, q10, q90, anchors)
  Appends test rows to results/forecasting_results.csv.

    python -m src.training.chronos_eval --dataset metr_la --context-len 288 --batch-size 1024 --split both
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from src import PROC, RESULTS
from src.training.metrics import masked_metrics
from src.training.results import append_rows

N_OUT = 12


def _build_context(speed: np.ndarray, mask: np.ndarray, anchor: int, context_len: int) -> np.ndarray:
    """Return (N, context_len) float32 with masked readings set to NaN and left-padded with NaN if needed."""
    N = speed.shape[1]
    start = anchor - context_len + 1
    out = np.full((N, context_len), np.nan, dtype=np.float32)
    s0 = max(0, start)
    dst0 = s0 - start
    seg = speed[s0 : anchor + 1]
    msk = mask[s0 : anchor + 1]
    out[:, dst0:] = np.where(msk, seg, np.nan).T
    return out


def _eval_split(pipeline, speed, mask, anchors, split_name: str, context_len: int, batch_size: int,
                ckpt_dir: Path, run_name: str, ds: str, label: str, model_id: str) -> dict | None:
    import torch

    out_dir = (RESULTS / "predictions" if split_name == "test" else RESULTS / "predictions_val") / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{run_name}.npz"
    if out_file.exists():
        print(f"skip (already exists): {out_file}", flush=True)
        return None

    cdir = ckpt_dir / f"{ds}_{run_name}_{split_name}"
    cdir.mkdir(parents=True, exist_ok=True)
    chunk_size = 500
    n_anchors = len(anchors)
    N = speed.shape[1]
    y_hat = np.empty((n_anchors, N_OUT, N), dtype=np.float32)
    q10 = np.empty((n_anchors, N_OUT, N), dtype=np.float32)
    q90 = np.empty((n_anchors, N_OUT, N), dtype=np.float32)

    t0 = time.time()
    for c0 in range(0, n_anchors, chunk_size):
        c1 = min(n_anchors, c0 + chunk_size)
        cf = cdir / f"chunk_{c0}_{c1}.npz"
        if cf.exists():
            z = np.load(cf)
            y_hat[c0:c1], q10[c0:c1], q90[c0:c1] = z["y_hat"], z["q10"], z["q90"]
            continue

        # Flatten (chunk_anchors * N, context_len)
        ctx_list = [_build_context(speed, mask, int(a), context_len) for a in anchors[c0:c1]]
        ctx_arr = np.concatenate(ctx_list, axis=0)  # ((c1-c0)*N, context_len)
        n_series = ctx_arr.shape[0]
        med_out = np.empty((n_series, N_OUT), dtype=np.float32)
        lo_out = np.empty((n_series, N_OUT), dtype=np.float32)
        hi_out = np.empty((n_series, N_OUT), dtype=np.float32)

        for i in range(0, n_series, batch_size):
            b_ctx = torch.from_numpy(ctx_arr[i : i + batch_size])
            quantiles, _mean = pipeline.predict_quantiles(
                context=b_ctx,
                prediction_length=N_OUT,
                quantile_levels=[0.1, 0.5, 0.9],
            )
            q_np = quantiles.float().cpu().numpy()  # (B, N_OUT, 3)
            lo_out[i : i + batch_size] = q_np[:, :, 0]
            med_out[i : i + batch_size] = q_np[:, :, 1]
            hi_out[i : i + batch_size] = q_np[:, :, 2]

        # Reshape back to (c1-c0, N_OUT, N)
        ch_len = c1 - c0
        y_hat[c0:c1] = med_out.reshape(ch_len, N, N_OUT).transpose(0, 2, 1)
        q10[c0:c1] = lo_out.reshape(ch_len, N, N_OUT).transpose(0, 2, 1)
        q90[c0:c1] = hi_out.reshape(ch_len, N, N_OUT).transpose(0, 2, 1)
        np.savez_compressed(cf, y_hat=y_hat[c0:c1], q10=q10[c0:c1], q90=q90[c0:c1])
        print(f"  [{ds} {split_name} ctx={context_len}] {c1}/{n_anchors} anchors ({time.time() - t0:.1f}s)", flush=True)

    np.savez_compressed(out_file, y_hat=y_hat, q10=q10, q90=q90, anchors=anchors.astype(np.int64))
    elapsed = time.time() - t0
    if split_name == "test":
        off = np.arange(1, N_OUT + 1)
        Y = speed[anchors[:, None] + off]
        M = mask[anchors[:, None] + off]
        met = masked_metrics(y_hat, Y, M)
        info = {"params": 0, "epochs": 0, "best_epoch": 0, "sec_per_epoch": round(elapsed, 2),
                "peak_gpu_mb": 0.0, "device": model_id}
        append_rows(ds, label, f"ctx={context_len}, zero-shot", 0, "test", met, out_file, info)
        print(f"TEST {ds} {run_name}: " + ", ".join(f"h{h} MAE {m['MAE']:.3f}" for h, m in met.items()), flush=True)
        return met
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["metr_la", "pems_bay"])
    ap.add_argument("--model", default="amazon/chronos-bolt-small")
    ap.add_argument("--context-len", type=int, default=288)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--split", choices=["val", "test", "both"], default="both")
    ap.add_argument("--ckpt-dir", default="/content/chronos_ckpts")
    args = ap.parse_args()

    import torch
    from chronos import BaseChronosPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    print(f"Loading {args.model} on {device} ({dtype})...", flush=True)
    pipeline = BaseChronosPipeline.from_pretrained(args.model, device_map=device, dtype=dtype)

    d = PROC / args.dataset
    speed = np.load(d / "speed.npy").astype(np.float32)
    mask = np.load(d / "mask.npy")
    short = args.model.split("/")[-1].replace("-", "_")
    run_name = f"{short}_ctx{args.context_len}_s0"
    label = f"Chronos-Bolt ({args.context_len}w)"
    splits = ("val", "test") if args.split == "both" else (args.split,)
    for sp in splits:
        anchors = np.load(d / f"anchors_{sp}.npy").astype(np.int64)
        _eval_split(pipeline, speed, mask, anchors, sp, args.context_len, args.batch_size,
                    Path(args.ckpt_dir), run_name, args.dataset, label, args.model)


if __name__ == "__main__":
    main()
