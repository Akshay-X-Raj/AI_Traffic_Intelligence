"""Evaluate the BERT / DistilBERT severity runs (Kaggle outputs in results/severity/bert/<model>_s<seed>/) against a
TF-IDF + logistic-regression baseline trained on the SAME 150,000-text training subset and scored on the SAME 50,000-text
test subset (and its closure-word-masked copy). Metrics are recomputed here from the stored probabilities.
numpy / pandas / scikit-learn only (no torch).

    python -m src.nlp.severity_eval
Outputs: results/severity/severity_results.md, severity_metrics.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import src.nlp  # noqa: F401  (blocks torch in this process)
from src.nlp.ner_common import ANN_DIR

ROOT = Path(__file__).resolve().parents[2]
INC = ROOT / "datasets" / "processed" / "incidents_bay_2017"
RUNS = ROOT / "results" / "severity" / "bert"
SUB = ANN_DIR.parent / "severity" / "bert"
OUT = ROOT / "results" / "severity"
CLASSES = ["Low", "Medium", "High"]
FAMILY_PREFIXES = ("bert_s", "bert_clean_s", "deberta_v3_small_s", "distilbert_clean_s")


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (y, p), 1)
    per = {}
    for i, c in enumerate(CLASSES):
        tp, fp, fn = cm[i, i], cm[:, i].sum() - cm[i, i], cm[i, :].sum() - cm[i, i]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4),
                  "f1": round(float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0, 4), "support": int(cm[i].sum())}
    return {"macro_f1": round(float(np.mean([v["f1"] for v in per.values()])), 4),
            "accuracy": round(float(np.trace(cm) / cm.sum()), 4), "per_class": per, "confusion": cm.tolist()}


def bay_split_metrics(y_bay: np.ndarray, p_bay: np.ndarray, splits: np.ndarray) -> dict:
    out = {"all": metrics(y_bay, p_bay)}
    for sp in ("train", "val", "test"):
        m = splits == sp
        if m.any():
            out[sp] = metrics(y_bay[m], p_bay[m])
    return out


def main() -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    lab = {c: i for i, c in enumerate(CLASSES)}
    bay_all_ids = set(pd.read_parquet(INC / "incidents_bay_2017.parquet", columns=["ID"])["ID"].astype(str))
    d = {s: pd.read_parquet(SUB / f"{s}.parquet") for s in ("train", "val", "test", "test_masked", "bay_incidents")}
    assert int(d["train"]["ID"].astype(str).isin(bay_all_ids).sum()) == 0, "PeMS-BAY 2017 ID leaked into train"
    assert int(d["val"]["ID"].astype(str).isin(bay_all_ids).sum()) == 0, "PeMS-BAY 2017 ID leaked into val"

    y = {s: d[s]["label"].map(lab).to_numpy() for s in d}
    no_bay_mask = ~d["test"]["ID"].astype(str).isin(bay_all_ids).to_numpy()
    bay_splits = d["bay_incidents"]["split"].to_numpy()
    bay_ids = d["bay_incidents"]["ID"].astype(str).to_numpy()

    res = {
        "test_rows": int(len(y["test"])),
        "test_no_bay_rows": int(no_bay_mask.sum()),
        "test_label_share": d["test"]["label"].value_counts(normalize=True).round(4).to_dict(),
        "bay_2017_excluded_from_train_val": True,
        "masked_rows_changed": int((d["test"]["Description"] != d["test_masked"]["Description"]).sum()),
        "models": {},
    }
    # TF-IDF + LR on the leak-free training subset (class-balanced, as the transformer loss)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    clf = LogisticRegression(max_iter=1000, C=4.0, class_weight="balanced")
    clf.fit(vec.fit_transform(d["train"]["Description"]), y["train"])
    col_order = [list(clf.classes_).index(i) for i in range(len(CLASSES))]
    p_bay_tfidf = clf.predict_proba(vec.transform(d["bay_incidents"]["Description"]))[:, col_order].astype(np.float32)
    np.savez_compressed(INC / "severity_probs_tfidf_clean.npz", ids=bay_ids, p=p_bay_tfidf, y=y["bay_incidents"])

    tfidf_pred = {s: clf.predict(vec.transform(d[s]["Description"])) for s in ("test", "test_masked")}
    tfidf_res = {
        "test": metrics(y["test"], tfidf_pred["test"]),
        "test_masked": metrics(y["test_masked"], tfidf_pred["test_masked"]),
        "test_no_bay": metrics(y["test"][no_bay_mask], tfidf_pred["test"][no_bay_mask]),
        "test_masked_no_bay": metrics(y["test_masked"][no_bay_mask], tfidf_pred["test_masked"][no_bay_mask]),
        "bay_incidents": bay_split_metrics(y["bay_incidents"], p_bay_tfidf.argmax(1), bay_splits),
    }
    strict_p = SUB / "test_masked_strict.parquet"
    if strict_p.exists():
        ms_df = pd.read_parquet(strict_p)
        ms_pred = clf.predict(vec.transform(ms_df["Description"]))
        tfidf_res["test_masked_strict"] = metrics(y["test"], ms_pred)
        tfidf_res["test_masked_strict_no_bay"] = metrics(y["test"][no_bay_mask], ms_pred[no_bay_mask])
    res["models"]["TF-IDF + LR"] = tfidf_res
    res["models"]["Majority (Low)"] = {
        "test": metrics(y["test"], np.zeros_like(y["test"])),
        "test_masked": metrics(y["test_masked"], np.zeros_like(y["test_masked"])),
        "test_no_bay": metrics(y["test"][no_bay_mask], np.zeros_like(y["test"][no_bay_mask])),
        "test_masked_no_bay": metrics(y["test_masked"][no_bay_mask], np.zeros_like(y["test_masked"][no_bay_mask])),
        "bay_incidents": bay_split_metrics(y["bay_incidents"], np.zeros_like(y["bay_incidents"]), bay_splits),
    }
    # Transformer runs (legacy + leak-free Phase 3 runs)
    deberta_bay_probs = []
    for run in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        if not (run / "probs_test.npz").exists() or not (run / "probs_test_masked.npz").exists():
            continue
        m = {}
        for s in ("test", "test_masked"):
            z = np.load(run / f"probs_{s}.npz")
            assert np.array_equal(z["y"], y[s]), f"{run.name}: stored labels differ from the subset"
            pred = z["p"].argmax(1)
            m[s] = metrics(z["y"], pred)
            m[f"{s}_no_bay"] = metrics(z["y"][no_bay_mask], pred[no_bay_mask])
        bay_npz = run / "probs_bay_incidents.npz"
        if bay_npz.exists():
            zb = np.load(bay_npz, allow_pickle=False)
            assert np.array_equal(zb["y"], y["bay_incidents"]), f"{run.name}: bay_incidents labels differ"
            m["bay_incidents"] = bay_split_metrics(zb["y"], zb["p"].argmax(1), bay_splits)
            if run.name.startswith("deberta_v3_small_s"):
                deberta_bay_probs.append(zb["p"].astype(np.float32))
        info = json.loads((run / "metrics.json").read_text())
        m["best_epoch"], m["gpu"] = info["best_epoch"], info["gpu"]
        res["models"][run.name] = m

    if deberta_bay_probs:
        p_deb = np.mean(deberta_bay_probs, axis=0).astype(np.float32)
        np.savez_compressed(INC / "severity_probs_deberta.npz", ids=bay_ids, p=p_deb, y=y["bay_incidents"],
                            n_seeds=np.array(len(deberta_bay_probs), dtype=np.int32))

    # Multi-seed mean ± std summaries for every family with >= 2 seeds
    family_summaries = {}
    for pref in FAMILY_PREFIXES:
        runs = [v for k, v in res["models"].items() if k.startswith(pref)]
        if len(runs) >= 2:
            fam = pref.rstrip("_s")
            family_summaries[fam] = {}
            for s in ("test", "test_masked", "test_no_bay"):
                f = [b[s]["macro_f1"] for b in runs]
                family_summaries[fam][s] = {
                    "macro_f1_mean": round(float(np.mean(f)), 4),
                    "macro_f1_std": round(float(np.std(f, ddof=1)), 4),
                    "seeds": len(f),
                }
            if pref == "bert_s":
                for s in ("test", "test_masked"):
                    res[f"bert_mean_std_{s}"] = family_summaries[fam][s]
    res["family_summaries"] = family_summaries

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "severity_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = ["# Severity classifier results (3 real classes, template-disjoint test subset)", "",
          f"Test: {res['test_rows']:,} records (natural mix: " + ", ".join(f"{k} {v:.1%}" for k, v in res["test_label_share"].items()) +
          f"). Masked test: the same records with closure words replaced by [MASK] ({res['masked_rows_changed']:,} records changed). "
          f"Leak-free subset check: 0 of 3,497 PeMS-BAY 2017 incidents in train/val; `test_no_bay` excludes the "
          f"{res['test_rows'] - res['test_no_bay_rows']} Bay incidents present in the legacy test split.", "",
          "| Model | Macro-F1 | Accuracy | F1 Low | F1 Medium | F1 High | Macro-F1 masked | Macro-F1 (`test_no_bay`) | Bay 2017 F1 (all) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in res["models"].items():
        t, pc = v["test"], v["test"]["per_class"]
        bay_f1 = f"{v['bay_incidents']['all']['macro_f1']:.4f}" if "bay_incidents" in v else "—"
        md.append(f"| {k} | {t['macro_f1']:.4f} | {t['accuracy']:.4f} | {pc['Low']['f1']:.3f} | {pc['Medium']['f1']:.3f} | "
                  f"{pc['High']['f1']:.3f} | {v['test_masked']['macro_f1']:.4f} | {v['test_no_bay']['macro_f1']:.4f} | {bay_f1} |")
    if family_summaries:
        md.append("")
        for fam, fs in family_summaries.items():
            t, tm = fs["test"], fs["test_masked"]
            md.append(f"**{fam}** (mean ± std over {t['seeds']} seeds): macro-F1 **{t['macro_f1_mean']:.4f} ± {t['macro_f1_std']:.4f}**; "
                      f"with closure words masked {tm['macro_f1_mean']:.4f} ± {tm['macro_f1_std']:.4f}.")
    (OUT / "severity_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
