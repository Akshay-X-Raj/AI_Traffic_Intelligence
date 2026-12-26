"""Build the PeMS-BAY incident channel variants for experiments E4/E5 (blueprint 12.3-12.7, 19.4).

Activation follows scripts/map_incidents_to_sensors.py exactly: an incident is active at its primary sensors (within 1 km,
same freeway, direction not contradicted) for bins [start_bin, start_bin + D_default) with D_default from the
training period only; per (time step, sensor) the channels are aggregated as in blueprint 12.4. The rebuild is checked
against the data stage's four structured channels before anything is written.

Variants (sparse parquet, columns t_idx, node_idx + 9 channels in metadata order), in
datasets/processed/incidents_bay_2017/channels/:
  full        all nine channels; severity = expected severity from the DistilBERT probabilities, NER-derived type/lanes/closure
  structured  structured-only control: severity from the dataset's Severity column (mapping A), no text (type/lanes/closure = 0)
  shuffled    full, but incident start bins permuted among incidents of the same split (destroys the time alignment)
  lookahead   full, but active until the recorded end time and elapsed scaled by the recorded duration (labelled upper bound)
The "flag only" variant is the full file restricted to channel incident_active (selected at load time).

    python -m src.nlp.build_incident_channels [--check-only]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import src.nlp  # noqa: F401  (blocks torch)

ROOT = Path(__file__).resolve().parents[2]
INC = ROOT / "datasets" / "processed" / "incidents_bay_2017"
OUT = INC / "channels"
SEV_LEVEL = {"Low": 1 / 3, "Medium": 2 / 3, "High": 1.0}   # blueprint 10.7 expected severity (no "None" class here)


def _load_meta() -> tuple[list[str], float, float]:
    meta = json.loads((INC / "incident_tensor_metadata.json").read_text(encoding="utf-8"))
    return meta["channel_order"], meta["d_default_min"], meta["sigma_km"]


def activate(tb: pd.DataFrame, prim: pd.DataFrame, attrs: pd.DataFrame, lookahead: bool = False) -> pd.DataFrame:
    """tb: ID, start_bin, end_excl, dur_min; prim: ID, node_idx, distance_km; attrs: ID + per-incident NLP values."""
    ch, _, sigma = _load_meta()
    p = prim.merge(tb, on="ID")
    lens = (p.end_excl - p.start_bin).clip(lower=0).to_numpy()
    rep = np.repeat(np.arange(len(p)), lens)
    off = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    act = pd.DataFrame({"t_idx": p.start_bin.to_numpy()[rep] + off, "node_idx": p.node_idx.to_numpy()[rep],
                        "ID": p.ID.to_numpy()[rep], "elapsed_min": off * 5.0, "distance_km": p.distance_km.to_numpy()[rep],
                        "start_bin": p.start_bin.to_numpy()[rep], "dur_min": p.dur_min.to_numpy()[rep]})
    act = act.merge(attrs, on="ID", how="left").sort_values(["t_idx", "node_idx", "start_bin"], kind="stable")
    g = act.groupby(["t_idx", "node_idx"], sort=True)
    last = g.last()
    scale = last.dur_min if lookahead else _load_meta()[1]
    feat = pd.DataFrame({
        "incident_active": 1.0,
        "severity": g.severity.max(),
        "type_accident": g.type_accident.max(),
        "type_other": g.type_other.max(),
        "lanes_blocked": g.lanes_blocked.max(),
        "road_closed": g.road_closed.max(),
        "elapsed": np.minimum(last.elapsed_min, scale) / scale,
        "proximity": np.exp(-(g.distance_km.min() ** 2) / sigma ** 2),
        "n_active": g.ID.nunique().clip(upper=3) / 3,
    }).reset_index()
    return feat[["t_idx", "node_idx"] + ch].astype({"t_idx": "int32", "node_idx": "int16"})


def compute_split_ends(pems_dir: Path, shuf: pd.DataFrame, T: int) -> dict[str, int]:
    """Return exclusive upper bin boundaries per split, supporting both legacy PeMS-BAY and modern scaler schemas."""
    scaler_p = pems_dir / "scaler.json"
    sc = json.loads(scaler_p.read_text(encoding="utf-8")) if scaler_p.exists() else {}
    if "fit_rows" in sc:
        train_end = int(sc["fit_rows"][1]) + 1
    elif (shuf["split"] == "train").any():
        train_end = int(shuf.loc[shuf["split"] == "train", "start_bin"].max()) + 1
    else:
        train_end = T

    if "val_rows" in sc:
        val_end = int(sc["val_rows"][1]) + 1
    elif (pems_dir / "anchors_val.npy").exists():
        val_end = int(np.load(pems_dir / "anchors_val.npy")[-1]) + 1
    elif (shuf["split"] == "val").any():
        val_end = int(shuf.loc[shuf["split"] == "val", "start_bin"].max()) + 1
    else:
        val_end = T

    assert 0 < train_end <= val_end <= T, f"Invalid split boundaries: train_end={train_end}, val_end={val_end}, T={T}"
    split_end = {"train": train_end, "val": val_end, "test": T}
    for s, g in shuf.groupby("split")["start_bin"]:
        if s in split_end and len(g):
            max_b = int(g.max())
            assert max_b < split_end[s] or (s == "test" and max_b == T), f"Split {s!r} start_bin {max_b} >= end {split_end[s]}"
    return split_end


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--severity-source", choices=["auto", "deberta_calibrated", "deberta", "tfidf_clean", "distilbert"], default="auto",
                    help="which severity_probs_<source>.npz file to load (auto prefers deberta_calibrated, else deberta, else distilbert)")
    a = ap.parse_args()
    tbs = pd.read_parquet(INC / "incident_time_bins.parquet")
    mp = pd.read_parquet(INC / "incident_sensor_mapping.parquet")
    prim = mp[mp.primary & mp.ID.isin(tbs.ID)][["ID", "node_idx", "distance_km"]]
    T = int(np.load(ROOT / "datasets" / "processed" / "pems_bay" / "speed.npy", mmap_mode="r").shape[0])
    ch, d_min, _ = _load_meta()
    base = tbs[["ID", "start_bin", "active_end_bin_excl"]].rename(columns={"active_end_bin_excl": "end_excl"}).assign(dur_min=float(d_min))

    # 1) reproduce the data stage's structured channels
    dummy = pd.DataFrame({"ID": tbs.ID, "severity": 0.0, "type_accident": 0.0, "type_other": 0.0, "lanes_blocked": 0.0, "road_closed": 0.0})
    mine = activate(base, prim, dummy)
    ref = pd.read_parquet(INC / "incident_features_sparse.parquet")
    j = ref.merge(mine, on=["t_idx", "node_idx"], suffixes=("_ref", ""), how="outer", indicator=True)
    diff = {c: float(np.nanmax(np.abs(j[c + "_ref"] - j[c]))) for c in ("incident_active", "elapsed", "proximity", "n_active")}
    print(f"rebuild check: {len(ref)} reference rows, {len(mine)} rebuilt, unmatched {int((j._merge != 'both').sum())}, max abs diff {diff}")
    assert (j._merge == "both").all() and max(diff.values()) < 1e-6, "rebuild does not reproduce the data stage"
    if a.check_only:
        return

    # 2) per-incident attributes
    ner = pd.read_parquet(INC / "incident_nlp_ner.parquet")
    if a.severity_source == "auto":
        if (INC / "severity_probs_deberta_calibrated.npz").exists():
            sev_name = "deberta_calibrated"
        elif (INC / "severity_probs_deberta.npz").exists():
            sev_name = "deberta"
        else:
            sev_name = "distilbert"
    else:
        sev_name = a.severity_source
    sev_path = INC / f"severity_probs_{sev_name}.npz"
    probs = np.load(sev_path, allow_pickle=False)
    sev = pd.DataFrame({"ID": probs["ids"].astype(str), "severity": probs["p"] @ np.array([1 / 3, 2 / 3, 1.0])})
    text_attrs = ner[["ID", "type_accident", "type_other", "lanes_blocked", "road_closed"]].merge(sev, on="ID", how="left")
    assert text_attrs.severity.notna().all(), "missing severity for some incidents"
    struct_attrs = pd.DataFrame({"ID": ner.ID, "severity": ner.Severity.map({1: 1 / 3, 2: 1 / 3, 3: 2 / 3, 4: 1.0}),
                                 "type_accident": 0.0, "type_other": 0.0, "lanes_blocked": 0.0, "road_closed": 0.0})
    # shuffled control: permute start bins within each split and cap end_excl at the split boundary
    # so permuted train incidents cannot bleed into val (or val into test).
    rng = np.random.default_rng(a.seed)
    shuf = base.merge(tbs[["ID", "split"]], on="ID")
    split_end = compute_split_ends(ROOT / "datasets" / "processed" / "pems_bay", shuf, T)
    for s, idx in shuf.groupby("split").groups.items():
        perm_starts = rng.permutation(shuf.loc[idx, "start_bin"].to_numpy())
        shuf.loc[idx, "start_bin"] = perm_starts
        cap = min(int(split_end.get(s, T)), T)
        shuf.loc[idx, "end_excl"] = np.minimum(perm_starts + d_min // 5, cap)
    # look-ahead upper bound: active until the recorded end bin
    la = tbs[["ID", "start_bin", "recorded_end_bin"]].copy()
    la["end_excl"] = np.minimum(np.maximum(la.recorded_end_bin + 1, la.start_bin + 1), T)
    la["dur_min"] = ((la.end_excl - la.start_bin) * 5).astype(float)

    OUT.mkdir(parents=True, exist_ok=True)
    variants = {"full": activate(base, prim, text_attrs), "structured": activate(base, prim, struct_attrs),
                "shuffled": activate(shuf[["ID", "start_bin", "end_excl", "dur_min"]], prim, text_attrs),
                "lookahead": activate(la[["ID", "start_bin", "end_excl", "dur_min"]], prim, text_attrs, lookahead=True)}
    info = {"severity_source": sev_name}
    for k, v in variants.items():
        v.to_parquet(OUT / f"{k}.parquet", index=False)
        info[k] = {"rows": int(len(v)), "cells_pct": round(100 * len(v) / (T * 325), 4),
                   "channel_means_when_active": v[ch].mean().round(4).to_dict()}
    (OUT / "channels_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
