"""Phase 3 NLP cleanup tests: leak-free severity splits, blind NER IAA & adjudicated gold, Colab bundle (no torch)."""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.nlp  # noqa: F401  (blocks torch in this process)
from src.nlp.ner_agreement import token_kappas

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "datasets" / "annotations" / "severity" / "bert"
INC = ROOT / "datasets" / "processed" / "incidents_bay_2017"
RES = ROOT / "results"


def test_severity_subsets_zero_bay_leak():
    bay_all = pd.read_parquet(INC / "incidents_bay_2017.parquet", columns=["ID"])
    bay_mapped = pd.read_parquet(SUB / "bay_incidents.parquet", columns=["ID", "label"])
    bay_all_ids = set(bay_all["ID"].astype(str))
    bay_mapped_ids = set(bay_mapped["ID"].astype(str))

    for split in ("train", "val"):
        df = pd.read_parquet(SUB / f"{split}.parquet", columns=["ID"])
        ids = set(df["ID"].astype(str))
        assert len(ids & bay_all_ids) == 0, f"{split} overlaps incidents_bay_2017.parquet"
        assert len(ids & bay_mapped_ids) == 0, f"{split} overlaps bay_incidents.parquet"

    lab = {"Low": 0, "Medium": 1, "High": 2}
    te = pd.read_parquet(SUB / "test.parquet", columns=["label"])
    y_te = te["label"].map(lab).to_numpy()
    z = np.load(RES / "severity" / "bert" / "bert_s0" / "probs_test.npz")
    assert np.array_equal(z["y"], y_te), "test.parquet labels drifted from legacy bert_s0/probs_test.npz"

    pz = np.load(INC / "severity_probs_tfidf_clean.npz", allow_pickle=False)
    assert pz["p"].shape == (2175, 3)
    assert np.all(np.isfinite(pz["p"]))
    assert np.allclose(pz["p"].sum(axis=1), 1.0, atol=1e-5)


def test_ner_iaa_metrics_and_adjudicated_gold():
    texts = ["Accident on I-5 near Main St."]
    sp_a = [[[0, 8, "INCIDENT"], [12, 15, "ROAD"], [21, 28, "LOC"]]]
    sp_b = [[[0, 8, "INCIDENT"], [12, 15, "ROAD"], [21, 28, "LOC"]]]
    sp_c = [[[0, 8, "INCIDENT"], [12, 15, "LOC"], [21, 28, "LOC"]]]
    eq = token_kappas(texts, sp_a, sp_b)
    diff = token_kappas(texts, sp_a, sp_c)
    assert eq["token_bio_kappa"] == 1.0
    assert eq["token_label_kappa"] == 1.0
    assert diff["token_bio_kappa"] < 1.0

    iaa = json.loads((RES / "ner" / "iaa_metrics.json").read_text(encoding="utf-8"))
    pair = iaa["pairs"]["Akshat vs Akshay Raj"]
    assert pair["records"] == 100
    assert np.isfinite(pair["token_bio_kappa"])
    assert len(pair["entity_f1_ci95"]) == 2 and pair["entity_f1_ci95"][0] <= pair["entity_f1_ci95"][1]

    gs = json.loads((ROOT / "datasets" / "annotations" / "ner" / "gold" / "gold_summary.json").read_text(encoding="utf-8"))
    assert gs["gold_records"] == 466
    assert gs["excluded"] == []


def test_phase3_colab_bundle_and_notebook():
    bundle = ROOT / "colab" / "phase3_severity_bundle.zip"
    nb_path = ROOT / "colab" / "Phase3_DeBERTa_Severity.ipynb"
    if not bundle.exists() or not nb_path.exists():
        pytest.skip("local colab bundle not present")
    with zipfile.ZipFile(bundle, "r") as z:
        names = set(z.namelist())
    assert "src/training/severity_transformer.py" in names
    for fn in ("train.parquet", "val.parquet", "test.parquet", "test_masked.parquet", "bay_incidents.parquet"):
        assert f"datasets/annotations/severity/bert/{fn}" in names

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4


def test_compute_split_ends_pems_schema(tmp_path: Path):
    from src.nlp.build_incident_channels import compute_split_ends

    # Legacy PeMS-BAY scaler.json omits "val_rows"
    (tmp_path / "scaler.json").write_text(
        json.dumps({"fit_rows": [0, 99], "mean": 62.7, "std": 9.4}), encoding="utf-8"
    )
    np.save(tmp_path / "anchors_val.npy", np.array([100, 149], dtype=np.int64))
    shuf = pd.DataFrame({
        "ID": ["a", "b", "c"],
        "split": ["train", "val", "test"],
        "start_bin": [98, 148, 195],
    })
    ends = compute_split_ends(tmp_path, shuf, T=200)
    assert ends == {"train": 100, "val": 150, "test": 200}
    for _, row in shuf.iterrows():
        end_excl = min(int(row["start_bin"]) + 6, ends[row["split"]])
        assert end_excl <= ends[row["split"]]


def test_incident_bins_are_causal():
    tb = pd.read_parquet(INC / "incident_time_bins.parquet", columns=["start_local", "active_start_bin"])
    ts = pd.DatetimeIndex(np.load(ROOT / "datasets" / "processed" / "pems_bay" / "timestamps.npy"))
    active = tb[tb["active_start_bin"] < len(ts)]
    assert len(active) > 0
    assert (ts[active["active_start_bin"].to_numpy()] >= active["start_local"].to_numpy()).all()


def test_mask_strict_re():
    from src.nlp.severity_subsets import MASK_STRICT_RE
    s = MASK_STRICT_RE.sub("[MASK]", "Right lane blocked, shutdown and detour ahead")
    assert s == "Right lane [MASK], [MASK] and [MASK] ahead"
    info = json.loads((SUB / "subsets.json").read_text(encoding="utf-8"))
    assert "exact_normalized_text_overlap" in info
    assert info["masked_strict_rows_changed"] >= info["masked_rows_changed"]
    assert info["template_groups_shared_train_test"] == 0


def test_calibration_metrics_and_deberta_recalibration():
    from src.nlp.severity_eval import calibration_metrics
    y_syn = np.array([0, 1, 2, 0], dtype=np.int64)
    p_perf = np.eye(3, dtype=np.float64)[y_syn]
    cm = calibration_metrics(y_syn, p_perf)
    assert cm["ece"] == 0.0 and cm["brier"] == 0.0 and cm["nll"] < 1e-6

    sm = json.loads((RES / "severity" / "severity_metrics.json").read_text(encoding="utf-8"))
    ec = sm["deberta_ensemble_calibration"]
    assert ec["bay_calibrated"]["ece"] < ec["bay_raw"]["ece"]
    assert ec["bay_calibrated"]["nll"] < ec["bay_raw"]["nll"]
