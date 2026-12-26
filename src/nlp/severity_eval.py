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
    total = int(cm.sum())
    present = [v["f1"] for v in per.values() if v["support"] > 0]
    weighted = sum(v["f1"] * v["support"] for v in per.values()) / max(total, 1)
    return {"macro_f1": round(float(np.mean([v["f1"] for v in per.values()])), 4),
            "macro_f1_present": round(float(np.mean(present)) if present else 0.0, 4),
            "weighted_f1": round(float(weighted), 4),
            "accuracy": round(float(np.trace(cm) / max(total, 1)), 4),
            "per_class": per, "confusion": cm.tolist()}


def calibration_metrics(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict:
    """Top-label ECE, multiclass Brier score, and negative log-likelihood."""
    y = np.asarray(y, dtype=np.int64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    conf = p.max(axis=1)
    acc = (p.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            ece += float(m.mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    y_oh = np.eye(p.shape[1], dtype=np.float64)[y]
    brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))
    nll = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))
    return {"ece": round(ece, 4), "brier": round(brier, 4), "nll": round(nll, 4)}


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_vector_calibration(p_val: np.ndarray, y_val: np.ndarray) -> tuple[float, np.ndarray]:
    """Fit temperature T > 0 and class bias b (with b[-1]=0) on validation probabilities minimizing NLL."""
    from scipy.optimize import minimize

    y_val = np.asarray(y_val, dtype=np.int64)
    log_p = np.log(np.clip(np.asarray(p_val, dtype=np.float64), 1e-12, 1.0))
    idx = np.arange(len(y_val))

    def obj(theta: np.ndarray) -> float:
        T = float(np.exp(theta[0]))
        b = np.array([theta[1], theta[2], 0.0], dtype=np.float64)
        q = _softmax(log_p / T + b)
        return float(-np.mean(np.log(np.clip(q[idx, y_val], 1e-12, 1.0))))

    res = minimize(
        obj,
        x0=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(-2.5, 2.5), (-5.0, 5.0), (-5.0, 5.0)],
    )
    T = float(np.exp(res.x[0]))
    b = np.array([float(res.x[1]), float(res.x[2]), 0.0], dtype=np.float64)
    return T, b


def apply_vector_calibration(p: np.ndarray, T: float, b: np.ndarray) -> np.ndarray:
    log_p = np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0))
    return _softmax(log_p / float(T) + np.asarray(b, dtype=np.float64))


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
    bay_ids = np.asarray(d["bay_incidents"]["ID"].astype(str).tolist(), dtype="U")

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
    p_val_tfidf = clf.predict_proba(vec.transform(d["val"]["Description"]))[:, col_order].astype(np.float32)
    p_test_tfidf = clf.predict_proba(vec.transform(d["test"]["Description"]))[:, col_order].astype(np.float32)
    p_masked_tfidf = clf.predict_proba(vec.transform(d["test_masked"]["Description"]))[:, col_order].astype(np.float32)
    p_bay_tfidf = clf.predict_proba(vec.transform(d["bay_incidents"]["Description"]))[:, col_order].astype(np.float32)
    np.savez_compressed(INC / "severity_probs_tfidf_clean.npz", ids=bay_ids, p=p_bay_tfidf, y=y["bay_incidents"])

    T_tf, b_tf = fit_vector_calibration(p_val_tfidf, y["val"])
    tfidf_res = {
        "test": {**metrics(y["test"], p_test_tfidf.argmax(1)), **calibration_metrics(y["test"], p_test_tfidf)},
        "test_masked": metrics(y["test_masked"], p_masked_tfidf.argmax(1)),
        "test_no_bay": {**metrics(y["test"][no_bay_mask], p_test_tfidf.argmax(1)[no_bay_mask]),
                        **calibration_metrics(y["test"][no_bay_mask], p_test_tfidf[no_bay_mask])},
        "test_masked_no_bay": metrics(y["test_masked"][no_bay_mask], p_masked_tfidf.argmax(1)[no_bay_mask]),
        "bay_incidents": {**bay_split_metrics(y["bay_incidents"], p_bay_tfidf.argmax(1), bay_splits),
                          **calibration_metrics(y["bay_incidents"], p_bay_tfidf)},
        "calibration_val_fit": {
            "temperature": round(T_tf, 4),
            "bias": [round(float(x), 4) for x in b_tf],
            "test": calibration_metrics(y["test"], apply_vector_calibration(p_test_tfidf, T_tf, b_tf)),
            "bay_incidents": calibration_metrics(y["bay_incidents"], apply_vector_calibration(p_bay_tfidf, T_tf, b_tf)),
        },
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
    deberta_val_probs = []
    deberta_test_probs = []
    deberta_bay_probs = []
    for run in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        if not (run / "probs_test.npz").exists() or not (run / "probs_test_masked.npz").exists():
            continue
        m = {}
        raw_p = {}
        for s in ("test", "test_masked"):
            z = np.load(run / f"probs_{s}.npz")
            assert np.array_equal(z["y"], y[s]), f"{run.name}: stored labels differ from the subset"
            raw_p[s] = z["p"].astype(np.float32)
            pred = raw_p[s].argmax(1)
            m[s] = metrics(z["y"], pred)
            m[f"{s}_no_bay"] = metrics(z["y"][no_bay_mask], pred[no_bay_mask])
            if s == "test":
                m[s].update(calibration_metrics(z["y"], raw_p[s]))
                m[f"{s}_no_bay"].update(calibration_metrics(z["y"][no_bay_mask], raw_p[s][no_bay_mask]))
                if run.name.startswith("deberta_v3_small_s"):
                    deberta_test_probs.append(raw_p[s])
        bay_npz = run / "probs_bay_incidents.npz"
        p_bay_run = None
        if bay_npz.exists():
            zb = np.load(bay_npz, allow_pickle=False)
            assert np.array_equal(zb["y"], y["bay_incidents"]), f"{run.name}: bay_incidents labels differ"
            p_bay_run = zb["p"].astype(np.float32)
            m["bay_incidents"] = {**bay_split_metrics(zb["y"], p_bay_run.argmax(1), bay_splits),
                                  **calibration_metrics(zb["y"], p_bay_run)}
            if run.name.startswith("deberta_v3_small_s"):
                deberta_bay_probs.append(p_bay_run)
        val_npz = run / "probs_val.npz"
        if val_npz.exists():
            zv = np.load(val_npz, allow_pickle=False)
            pv_run = zv["p"].astype(np.float32)
            if not np.array_equal(zv["y"], y["val"]):
                # Legacy runs (e.g. bert_s*) were trained before PeMS-BAY 2017 IDs were removed from val.parquet.
                m["calibration_note"] = "val subset differs from current leak-free val.parquet"
            else:
                if run.name.startswith("deberta_v3_small_s"):
                    deberta_val_probs.append(pv_run)
                T_r, b_r = fit_vector_calibration(pv_run, zv["y"])
                cal_info = {
                    "temperature": round(T_r, 4),
                    "bias": [round(float(x), 4) for x in b_r],
                    "test": calibration_metrics(y["test"], apply_vector_calibration(raw_p["test"], T_r, b_r)),
                }
                if p_bay_run is not None:
                    p_bc = apply_vector_calibration(p_bay_run, T_r, b_r)
                    cal_info["bay_incidents"] = {
                        **calibration_metrics(y["bay_incidents"], p_bc),
                        "macro_f1": metrics(y["bay_incidents"], p_bc.argmax(1))["macro_f1"],
                    }
                m["calibration_val_fit"] = cal_info
        info = json.loads((run / "metrics.json").read_text())
        m["best_epoch"], m["gpu"] = info["best_epoch"], info["gpu"]
        res["models"][run.name] = m

    if deberta_bay_probs:
        p_deb = np.mean(deberta_bay_probs, axis=0).astype(np.float32)
        np.savez_compressed(INC / "severity_probs_deberta.npz", ids=bay_ids, p=p_deb, y=y["bay_incidents"],
                            n_seeds=np.array(len(deberta_bay_probs), dtype=np.int32))
        sev_w = np.array([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)
        bay_raw_m = metrics(y["bay_incidents"], p_deb.argmax(1))
        deb_ens = {
            "n_seeds": len(deberta_bay_probs),
            "bay_raw": {**calibration_metrics(y["bay_incidents"], p_deb),
                        "macro_f1": bay_raw_m["macro_f1"],
                        "weighted_f1": bay_raw_m["weighted_f1"],
                        "high_recall": bay_raw_m["per_class"]["High"]["recall"],
                        "high_f1": bay_raw_m["per_class"]["High"]["f1"],
                        "supports": {c: bay_raw_m["per_class"][c]["support"] for c in CLASSES},
                        "mean_severity_expected": round(float(np.mean(p_deb @ sev_w)), 4),
                        "mean_class_shares": [round(float(x), 4) for x in p_deb.mean(axis=0)]},
        }
        if deberta_val_probs:
            p_deb_val = np.mean(deberta_val_probs, axis=0).astype(np.float32)
            T_e, b_e = fit_vector_calibration(p_deb_val, y["val"])
            p_deb_cal = apply_vector_calibration(p_deb, T_e, b_e).astype(np.float32)
            np.savez_compressed(
                INC / "severity_probs_deberta_calibrated.npz",
                ids=bay_ids,
                p=p_deb_cal,
                y=y["bay_incidents"],
                temperature=np.array(T_e, dtype=np.float32),
                bias=b_e.astype(np.float32),
                n_seeds=np.array(len(deberta_bay_probs), dtype=np.int32),
            )
            deb_ens["temperature"] = round(T_e, 4)
            deb_ens["bias"] = [round(float(x), 4) for x in b_e]
            bay_cal_m = metrics(y["bay_incidents"], p_deb_cal.argmax(1))
            deb_ens["bay_calibrated"] = {
                **calibration_metrics(y["bay_incidents"], p_deb_cal),
                "macro_f1": bay_cal_m["macro_f1"],
                "weighted_f1": bay_cal_m["weighted_f1"],
                "high_recall": bay_cal_m["per_class"]["High"]["recall"],
                "high_f1": bay_cal_m["per_class"]["High"]["f1"],
                "supports": {c: bay_cal_m["per_class"][c]["support"] for c in CLASSES},
                "mean_severity_expected": round(float(np.mean(p_deb_cal @ sev_w)), 4),
                "mean_class_shares": [round(float(x), 4) for x in p_deb_cal.mean(axis=0)],
            }
            if deberta_test_probs:
                p_deb_te = np.mean(deberta_test_probs, axis=0).astype(np.float32)
                p_deb_te_cal = apply_vector_calibration(p_deb_te, T_e, b_e)
                te_raw_m = metrics(y["test"], p_deb_te.argmax(1))
                te_cal_m = metrics(y["test"], p_deb_te_cal.argmax(1))
                deb_ens["test_raw"] = {**calibration_metrics(y["test"], p_deb_te),
                                       "macro_f1": te_raw_m["macro_f1"],
                                       "weighted_f1": te_raw_m["weighted_f1"],
                                       "high_recall": te_raw_m["per_class"]["High"]["recall"],
                                       "high_f1": te_raw_m["per_class"]["High"]["f1"]}
                deb_ens["test_calibrated"] = {**calibration_metrics(y["test"], p_deb_te_cal),
                                              "macro_f1": te_cal_m["macro_f1"],
                                              "weighted_f1": te_cal_m["weighted_f1"],
                                              "high_recall": te_cal_m["per_class"]["High"]["recall"],
                                              "high_f1": te_cal_m["per_class"]["High"]["f1"]}
        res["deberta_ensemble_calibration"] = deb_ens

    # Multi-seed mean ± std summaries for every family with >= 2 seeds
    family_summaries = {}
    for pref in FAMILY_PREFIXES:
        runs = [v for k, v in res["models"].items() if k.startswith(pref)]
        if len(runs) >= 2:
            fam = pref.removesuffix("_s")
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
    bay_sup = {c: int((y["bay_incidents"] == lab[c]).sum()) for c in CLASSES}
    bay_test_m = (d["bay_incidents"]["split"].to_numpy() == "test")
    bay_test_sup = {c: int((y["bay_incidents"][bay_test_m] == lab[c]).sum()) for c in CLASSES}
    md = ["# Severity classifier results (3 real classes, template-disjoint test subset)", "",
          f"Test: {res['test_rows']:,} records (natural mix: " + ", ".join(f"{k} {v:.1%}" for k, v in res["test_label_share"].items()) +
          f"). Masked test: the same records with closure words replaced by [MASK] ({res['masked_rows_changed']:,} records changed). "
          f"Leak-free subset check: 0 of {len(bay_all_ids):,} PeMS-BAY 2017 incidents in train/val; `test_no_bay` excludes the "
          f"{res['test_rows'] - res['test_no_bay_rows']} Bay incidents present in the legacy test split.",
          "",
          f"Bay 2017 mapped subset (`bay_incidents`): {len(y['bay_incidents']):,} of {len(bay_all_ids):,} total Bay 2017 incidents "
          f"(supports: Low={bay_sup['Low']:,}, Medium={bay_sup['Medium']:,}, High={bay_sup['High']:,}). "
          f"Because High has only n={bay_sup['High']} overall (test split n={int(bay_test_m.sum())}: "
          f"Low={bay_test_sup['Low']}, Medium={bay_test_sup['Medium']}, High={bay_test_sup['High']}), "
          f"both 3-class macro-F1 and weighted-F1 / present-class macro-F1 are reported below.", "",
          "| Model | Macro-F1 | Accuracy | F1 Low | F1 Medium | F1 High | Macro-F1 masked | Macro-F1 (`test_no_bay`) | Bay 2017 3-cls F1 | Bay 2017 w-F1 | Bay test 2-cls F1 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in res["models"].items():
        t, pc = v["test"], v["test"]["per_class"]
        bay_f1 = f"{v['bay_incidents']['all']['macro_f1']:.4f}" if "bay_incidents" in v else "—"
        bay_wf1 = f"{v['bay_incidents']['all']['weighted_f1']:.4f}" if "bay_incidents" in v else "—"
        bay_tf1 = f"{v['bay_incidents']['test']['macro_f1_present']:.4f}" if "bay_incidents" in v and "test" in v["bay_incidents"] else "—"
        md.append(f"| {k} | {t['macro_f1']:.4f} | {t['accuracy']:.4f} | {pc['Low']['f1']:.3f} | {pc['Medium']['f1']:.3f} | "
                  f"{pc['High']['f1']:.3f} | {v['test_masked']['macro_f1']:.4f} | {v['test_no_bay']['macro_f1']:.4f} | {bay_f1} | {bay_wf1} | {bay_tf1} |")
    if family_summaries:
        md.append("")
        for fam, fs in family_summaries.items():
            t, tm = fs["test"], fs["test_masked"]
            md.append(f"**{fam}** (mean ± std over {t['seeds']} seeds): macro-F1 **{t['macro_f1_mean']:.4f} ± {t['macro_f1_std']:.4f}**; "
                      f"with closure words masked {tm['macro_f1_mean']:.4f} ± {tm['macro_f1_std']:.4f}.")
    if "deberta_ensemble_calibration" in res:
        ec = res["deberta_ensemble_calibration"]
        md += ["", "## Probability calibration (validation-fitted temperature + class bias)", "",
               "| Split / variant | ECE (10-bin) | Brier | NLL | Macro-F1 | Weighted-F1 | High Recall | High F1 | Mean expected severity |",
               "|---|---|---|---|---|---|---|---|---|"]
        br = ec["bay_raw"]
        md.append(f"| DeBERTa ensemble — Bay 2017 (raw) | {br['ece']:.4f} | {br['brier']:.4f} | {br['nll']:.4f} | {br['macro_f1']:.4f} | {br['weighted_f1']:.4f} | {br['high_recall']:.4f} | {br['high_f1']:.4f} | {br['mean_severity_expected']:.4f} |")
        if "bay_calibrated" in ec:
            bc = ec["bay_calibrated"]
            md.append(f"| DeBERTa ensemble — Bay 2017 (calibrated, T={ec['temperature']:.4f}) | {bc['ece']:.4f} | {bc['brier']:.4f} | {bc['nll']:.4f} | {bc['macro_f1']:.4f} | {bc['weighted_f1']:.4f} | {bc['high_recall']:.4f} | {bc['high_f1']:.4f} | {bc['mean_severity_expected']:.4f} |")
        if "test_raw" in ec and "test_calibrated" in ec:
            tr_, tc_ = ec["test_raw"], ec["test_calibrated"]
            md.append(f"| DeBERTa ensemble — test (raw) | {tr_['ece']:.4f} | {tr_['brier']:.4f} | {tr_['nll']:.4f} | {tr_['macro_f1']:.4f} | {tr_['weighted_f1']:.4f} | {tr_['high_recall']:.4f} | {tr_['high_f1']:.4f} | — |")
            md.append(f"| DeBERTa ensemble — test (calibrated) | {tc_['ece']:.4f} | {tc_['brier']:.4f} | {tc_['nll']:.4f} | {tc_['macro_f1']:.4f} | {tc_['weighted_f1']:.4f} | {tc_['high_recall']:.4f} | {tc_['high_f1']:.4f} | — |")
        md += ["",
               "> **Calibration trade-off note:** Validation-fitted vector calibration corrects class-weighted training "
               "logits back toward natural imbalanced priors, improving probability calibration and weighted-F1 while "
               "reducing argmax `High`-class recall on the test split. Use calibrated probabilities for continuous "
               "expected-severity estimation (`severity_probs_deberta_calibrated.npz`) and raw class-weighted logits "
               "when maximizing argmax macro-F1. On Bay 2017 (`bay_incidents`), `High` has only n=3 records, contributing "
               "one third of 3-class macro-F1."]
    (OUT / "severity_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
