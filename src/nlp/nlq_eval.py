"""E8 evaluation (blueprint 10.8, Table R10): intent accuracy, slot F1 and exact-match frame accuracy of the query parser
on the HELD-OUT, TEAM-WRITTEN test set datasets/annotations/nlq/test_queries.csv (see that folder's README).

Two systems: "Rules" (trigger-phrase rules, else fallback) and "Rules + TF-IDF/LR" (rules, else the classifier trained
on the synthetic templates). Slots are compared as (slot, value) pairs: places after resolving both gold and predicted
text to the gazetteer name (unresolvable text is compared lower-cased), avoid split into its items, times as written in
the canonical form ("now", "+20m", "HH:MM"). Micro precision / recall / F1 over all pairs. A frame is an exact match when
the intent and every slot agree.
    python -m src.nlp.nlq_eval            # metrics -> results/nlq/
    python -m src.nlp.nlq_eval --check    # only validate the CSV (format, labels) without scoring
"""
from __future__ import annotations

import argparse
import re
import sys

import pandas as pd

from src import RESULTS, ROOT
from src.nlp.nl_query import INTENTS, SLOTS, parse, resolve_place

CSV = ROOT / "datasets" / "annotations" / "nlq" / "test_queries.csv"
AVOID = {"congestion", "incidents", "highways"}
TIME = re.compile(r"^(now|\+\d{1,3}m|([01]\d|2[0-3]):[0-5]\d)$")


def canon_place(v):
    if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == "":
        return None
    g = resolve_place(str(v).lower().strip())
    return g["name"] if g else str(v).lower().strip()


def pairs(frame: dict) -> set:
    out = set()
    for k in ("origin", "destination", "location"):
        p = canon_place(frame.get(k))
        if p:
            out.add((k, p))
    for k in ("depart_time", "preference"):
        v = frame.get(k)
        if v is not None and not (isinstance(v, float) and pd.isna(v)) and str(v).strip():
            out.add((k, str(v).strip().lower()))
    av = frame.get("avoid")
    items = av if isinstance(av, list) else [x.strip() for x in str(av or "").split(";") if x.strip() and str(av) != "nan"]
    out |= {("avoid", a) for a in items}
    return out


def check(df: pd.DataFrame) -> list[str]:
    errs = []
    need = ["id", "author", "text", "intent"] + SLOTS
    missing = [c for c in need if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    for r in df.itertuples():
        if r.intent not in INTENTS:
            errs.append(f"{r.id}: intent {r.intent!r} not in {INTENTS}")
        if isinstance(r.depart_time, str) and r.depart_time.strip() and not TIME.match(r.depart_time.strip()):
            errs.append(f"{r.id}: depart_time {r.depart_time!r} must be now, +Nm or HH:MM")
        if isinstance(r.preference, str) and r.preference.strip() and r.preference.strip() not in ("fastest", "shortest"):
            errs.append(f"{r.id}: preference must be fastest or shortest")
        if isinstance(r.avoid, str):
            bad = {a.strip() for a in r.avoid.split(";") if a.strip()} - AVOID
            if bad:
                errs.append(f"{r.id}: avoid values {bad} not in {sorted(AVOID)}")
    if df.id.duplicated().any():
        errs.append(f"duplicate ids: {list(df.id[df.id.duplicated()])}")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--csv", default=str(CSV))
    a = ap.parse_args()
    df = pd.read_csv(a.csv, dtype=str, keep_default_na=False).replace({"": None})
    errs = check(df)
    print(f"{len(df)} queries by {sorted(df.author.dropna().unique())}; {len(errs)} format problems")
    for e in errs:
        print("  ", e)
    if errs or a.check:
        sys.exit(1 if errs else 0)
    rows, detail = [], []
    for name, use_clf in (("Rules", False), ("Rules + TF-IDF/LR", True)):
        tp = fp = fn = ok_int = ok_frame = 0
        for r in df.itertuples():
            gold = {k: getattr(r, k) for k in ["intent"] + SLOTS}
            pred = parse(r.text, use_classifier=use_clf)
            g, p = pairs(gold), pairs(pred)
            tp += len(g & p); fp += len(p - g); fn += len(g - p)
            ok_i = pred["intent"] == gold["intent"]
            ok_int += ok_i
            ok_frame += ok_i and g == p
            if use_clf:
                detail.append({"id": r.id, "text": r.text, "gold_intent": gold["intent"], "pred_intent": pred["intent"],
                               "missing": sorted(g - p), "extra": sorted(p - g)})
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"system": name, "n": len(df), "intent_accuracy": round(ok_int / len(df), 3),
                     "slot_precision": round(prec, 3), "slot_recall": round(rec, 3),
                     "slot_F1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
                     "frame_exact_match": round(ok_frame / len(df), 3)})
    out = RESULTS / "nlq"
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "nlq_eval.csv", index=False)
    det = pd.DataFrame(detail)
    det.to_csv(out / "nlq_errors.csv", index=False)
    md = ["# E8 query interface: held-out team-written test set", "",
          f"Generated by `src/nlp/nlq_eval.py`; n = {len(df)} queries written by {', '.join(sorted(df.author.dropna().unique()))}. "
          "Small, self-authored set: report as such. Synopsis targets: intent accuracy >= 0.90, slot F1 >= 0.88.", "",
          res.to_markdown(index=False), "", f"Intent confusion (Rules + TF-IDF/LR):", "",
          pd.crosstab(det.gold_intent, det.pred_intent).to_markdown(), "",
          f"Queries with any error: {int(((det.gold_intent != det.pred_intent) | det.missing.map(len).astype(bool) | det.extra.map(len).astype(bool)).sum())} "
          "(listed in nlq_errors.csv)."]
    (out / "nlq_eval.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
