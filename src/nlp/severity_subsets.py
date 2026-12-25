"""Prepare the BERT severity subsets (blueprint 10.7), numpy/pandas only (no torch).

From the template-disjoint split of severity_dataset.parquet (PeMS-BAY test period held out):
  train: up to 150,000 rows, the majority class Low capped so it is at most 2/3 of the subset (training split only;
         validation and test keep the natural distribution, as the blueprint requires)
  val:   20,000 rows, natural distribution        test: 50,000 rows, natural distribution
  test_masked: the same test rows with closure words ("closed", "closure", "close") replaced by [MASK], to measure how
         much the model depends on them (leakage check).
Output: datasets/annotations/severity/bert/{train,val,test,test_masked}.parquet + subsets.json

    python -m src.nlp.severity_subsets
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from src.nlp.ner_common import ANN_DIR

ROOT = Path(__file__).resolve().parents[2]
INC = ROOT / "datasets" / "processed" / "incidents_bay_2017"
SEV = ANN_DIR.parent / "severity"
OUT = SEV / "bert"
MASK_RE = re.compile(r"\b(closed|closure|closures|close)\b", re.I)
MASK_STRICT_RE = re.compile(
    r"\b(closed|closure|closures|close|closing|closes|shut\s*down|shutdown|blocked|blockage|impassable|detour)\b",
    re.I,
)
MAP_A = {1: "Low", 2: "Low", 3: "Medium", 4: "High"}


def _norm_desc(s: str) -> str:
    return " ".join(str(s).lower().split())


def _text_overlap(src_df: pd.DataFrame, tgt_df: pd.DataFrame) -> dict[str, int]:
    src_norm = set(src_df["Description"].fillna("").map(_norm_desc))
    tgt_norm = tgt_df["Description"].fillna("").map(_norm_desc)
    hit = tgt_norm.isin(src_norm)
    return {"unique_descriptions": int(tgt_norm[hit].nunique()), "rows_in_target": int(hit.sum())}


def main(n_train: int = 150_000, n_val: int = 20_000, n_test: int = 50_000, seed: int = 0) -> None:
    d = pd.read_parquet(SEV / "severity_dataset.parquet", columns=["ID", "Description", "label", "Source", "year",
                                                                   "holdout_pems_bay_test_period", "split_template",
                                                                   "template_sig"])
    d = d[~d["holdout_pems_bay_test_period"]]

    bay_all = pd.read_parquet(INC / "incidents_bay_2017.parquet", columns=["ID", "Description", "Severity"])
    tb = pd.read_parquet(INC / "incident_time_bins.parquet", columns=["ID", "split"])
    bay_all_ids = set(bay_all["ID"].astype(str))
    bay_mapped_ids = set(tb["ID"].astype(str))

    tr, va, te = (d[d["split_template"] == s] for s in ("train", "val", "test"))
    # Exclude ALL PeMS-BAY 2017 incidents from train/val so severity probabilities on Bay incidents are leak-free.
    # Leave `te` untouched so test.parquet and test_masked.parquet stay row-identical to legacy probs_test*.npz.
    tr = tr[~tr["ID"].astype(str).isin(bay_all_ids)]
    va = va[~va["ID"].astype(str).isin(bay_all_ids)]

    # training subset: keep every Medium/High row up to the budget, fill the rest with Low (capped at 2/3)
    minority = tr[tr["label"] != "Low"].sample(frac=1, random_state=seed)
    n_min = min(len(minority), n_train // 3)
    minority = pd.concat([g.head(max(1, round(n_min * len(g) / len(minority))))
                          for _, g in minority.groupby("label")])
    low = tr[tr["label"] == "Low"].sample(n_train - len(minority), random_state=seed)
    train = pd.concat([minority, low]).sample(frac=1, random_state=seed)
    val = va.sample(n_val, random_state=seed)
    test = te.sample(n_test, random_state=seed)
    masked = test.assign(Description=test["Description"].str.replace(MASK_RE, "[MASK]", regex=True))
    masked_strict = test.assign(Description=test["Description"].str.replace(MASK_STRICT_RE, "[MASK]", regex=True))

    assert int(train["ID"].astype(str).isin(bay_all_ids).sum()) == 0, "PeMS-BAY 2017 ID leaked into train"
    assert int(val["ID"].astype(str).isin(bay_all_ids).sum()) == 0, "PeMS-BAY 2017 ID leaked into val"
    shared_template_sigs = len(set(train["template_sig"]) & set(test["template_sig"]))
    assert shared_template_sigs == 0, f"{shared_template_sigs} template_sig values shared between train and test"

    OUT.mkdir(parents=True, exist_ok=True)
    bay_df = tb[["ID", "split"]].merge(bay_all[["ID", "Description", "Severity"]], on="ID", how="left")
    bay_df["Description"] = bay_df["Description"].fillna("").astype(str)
    bay_df["label"] = bay_df["Severity"].astype(int).map(MAP_A)
    bay_df[["ID", "Description", "label", "split"]].to_parquet(OUT / "bay_incidents.parquet", index=False)

    info = {}
    for name, df in (("train", train), ("val", val), ("test", test), ("test_masked", masked),
                     ("test_masked_strict", masked_strict)):
        df[["ID", "Description", "label", "Source", "year"]].to_parquet(OUT / f"{name}.parquet", index=False)
        info[name] = {"rows": int(len(df)), "label_share": df["label"].value_counts(normalize=True).round(4).to_dict()}
    info["bay_incidents"] = {
        "rows": int(len(bay_df)),
        "label_share": bay_df["label"].value_counts(normalize=True).round(4).to_dict(),
    }
    info["masked_rows_changed"] = int((masked["Description"] != test["Description"]).sum())
    info["masked_strict_rows_changed"] = int((masked_strict["Description"] != test["Description"]).sum())
    info["template_groups_shared_train_test"] = shared_template_sigs
    info["exact_normalized_text_overlap"] = {
        "train_test": _text_overlap(train, test),
        "train_bay": _text_overlap(train, bay_df),
        "val_test": _text_overlap(val, test),
        "val_bay": _text_overlap(val, bay_df),
    }
    info["bay_2017_excluded_from_train_val"] = True
    info["bay_all_ids_count"] = len(bay_all_ids)
    info["bay_mapped_ids_count"] = len(bay_mapped_ids)
    info["bay_mapped_overlap"] = {
        "train": 0,
        "val": 0,
        "test": int(test["ID"].astype(str).isin(bay_mapped_ids).sum()),
    }
    info["bay_all_overlap"] = {
        "train": 0,
        "val": 0,
        "test": int(test["ID"].astype(str).isin(bay_all_ids).sum()),
    }
    (OUT / "subsets.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
