"""Severity classifier baselines (blueprint 10.7): majority class, source-only, TF-IDF + logistic regression.

Labels: mapping A (Low = Severity 1-2, Medium = 3, High = 4), from datasets/annotations/severity/severity_dataset.parquet.
The PeMS-BAY test period is held out. Three splits are evaluated: random (stratified), template-disjoint and time.
Headline metric: three-class macro-F1 on the real classes (the synthetic "None" class needs team-written messages and is
not part of this run). Leakage findings (source, year, duplicate text) are written next to the scores.

    python -m src.nlp.severity_baseline [--max-train N]
Outputs: results/severity/baseline_metrics.json, baseline_results.md. CPU only, no torch.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets" / "annotations" / "severity" / "severity_dataset.parquet"
OUT = ROOT / "results" / "severity"
CLASSES = ["Low", "Medium", "High"]


def scores(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)), 4),
            "per_class": {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4), "f1": round(float(f[i]), 4),
                              "support": int(s[i])} for i, c in enumerate(CLASSES)},
            "confusion_matrix(rows=true Low,Medium,High)": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train", type=int, default=0, help="cap on unique training texts (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    d = pd.read_parquet(DATA, columns=["ID", "Description", "Source", "year", "label", "holdout_pems_bay_test_period",
                                       "split_random", "split_template", "split_time"])
    bay_all_ids = set(pd.read_parquet(ROOT / "datasets" / "processed" / "incidents_bay_2017" / "incidents_bay_2017.parquet",
                                      columns=["ID"])["ID"].astype(str))
    d = d[~d["holdout_pems_bay_test_period"] & ~d["ID"].astype(str).isin(bay_all_ids)]
    findings = {
        "label_share": d["label"].value_counts(normalize=True).round(4).to_dict(),
        "label_share_by_source": pd.crosstab(d["Source"], d["label"], normalize="index").round(3).to_dict(orient="index"),
        "label_share_by_year": pd.crosstab(d["year"], d["label"], normalize="index").round(3).to_dict(orient="index"),
    }
    res = {"labels": "mapping A: Low = Severity 1-2, Medium = 3, High = 4 (3 real classes)",
           "excluded_pems_bay_2017_all_ids": len(bay_all_ids),
           "findings": findings, "splits": {}}
    for split in ("split_random", "split_template", "split_time"):
        t0 = time.time()
        tr, te = d[d[split] == "train"], d[d[split] == "test"]
        dup = float(te["Description"].isin(set(tr["Description"])).mean())
        # unique (text, label) pairs with their counts as sample weights: same fit, far less work
        g = tr.groupby(["Description", "label"], observed=True).size().reset_index(name="n")
        if a.max_train and len(g) > a.max_train:
            g = g.sample(a.max_train, random_state=a.seed)
        major = tr["label"].mode()[0]
        by_source = tr.groupby("Source")["label"].agg(lambda s: s.mode()[0])
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, lowercase=True, max_features=500_000)
        X = vec.fit_transform(g["Description"])
        w = g["n"].to_numpy(float)
        cw = {c: len(tr) / (len(CLASSES) * max(1, (tr["label"] == c).sum())) for c in CLASSES}  # "balanced" weights
        sw = w * g["label"].map(cw).to_numpy(float)
        clf = LogisticRegression(max_iter=300, C=4.0, solver="lbfgs")
        clf.fit(X, g["label"], sample_weight=sw / sw.mean())
        pred = clf.predict(vec.transform(te["Description"]))
        res["splits"][split.replace("split_", "")] = {
            "train_rows": int(len(tr)), "train_unique_texts": int(len(g)), "test_rows": int(len(te)),
            "test_rows_with_exact_text_in_train": round(dup, 4),
            "majority": scores(te["label"], np.full(len(te), major)),
            "source_only": scores(te["label"], te["Source"].map(by_source).fillna(major).to_numpy()),
            "tfidf_logreg": scores(te["label"], pred),
            "seconds": round(time.time() - t0, 1)}
        print(split, {k: v["macro_f1"] for k, v in res["splits"][split.replace("split_", "")].items() if isinstance(v, dict) and "macro_f1" in v},
              f"{time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "baseline_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = ["# Severity baselines (3 real classes, mapping A)", "",
          "| Split | Test rows | Test text also in train | Majority macro-F1 | Source-only macro-F1 | TF-IDF + LR macro-F1 | TF-IDF + LR accuracy | F1 Low / Medium / High |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in res["splits"].items():
        pc = v["tfidf_logreg"]["per_class"]
        md.append(f"| {k} | {v['test_rows']:,} | {v['test_rows_with_exact_text_in_train']:.1%} | {v['majority']['macro_f1']:.3f} | "
                  f"{v['source_only']['macro_f1']:.3f} | **{v['tfidf_logreg']['macro_f1']:.3f}** | {v['tfidf_logreg']['accuracy']:.3f} | "
                  f"{pc['Low']['f1']:.3f} / {pc['Medium']['f1']:.3f} / {pc['High']['f1']:.3f} |")
    (OUT / "baseline_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
