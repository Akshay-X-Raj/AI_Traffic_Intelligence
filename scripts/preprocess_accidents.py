"""Profile the full US Accidents CSV in chunks, then build the California, Bay-2017 and NLP datasets.

Outputs
  datasets/processed/us_accidents_ca/ca_accidents.parquet          every California record, all original columns
  datasets/processed/incidents_bay_2017/incidents_bay_2017.parquet  CA records inside the PeMS-BAY period and
                                                                    bounding box + margin, all original columns
  datasets/processed/incidents_bay_2017/ca_period_candidates.parquet CA records in the PeMS-BAY period with the
                                                                    geographic filter outcome (for the rejection report)
  datasets/processed/incidents_bay_2017/accidents_profile.json      full-file statistics and filter funnel
  datasets/annotations/severity/severity_dataset.parquet + label_mapping.json  (NLP pool, splits)
  datasets/annotations/ner/ner_to_annotate.jsonl + guideline + Label Studio config (EMPTY labels, to annotate)

Nothing is labelled here except by deterministic, documented rules on the original Severity column.
Usage: python scripts/preprocess_accidents.py [--chunksize 500000]
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from common import ANN, PROC, RAW, get_logger, write_json

log = get_logger("preprocess_accidents")
OUT = PROC / "incidents_bay_2017"
CA_OUT = PROC / "us_accidents_ca"
MARGIN_KM = 2.0  # = the largest matching radius (blueprint 12.2): an incident further than 2 km outside the
                 # sensor bounding box cannot be within 2 km of any sensor, so nothing usable is cut off.


def parse_time(s: pd.Series) -> pd.Series:
    """Start_Time/End_Time are local-time strings, some with fractional seconds; keep the first 19 chars."""
    return pd.to_datetime(s.astype("string").str.slice(0, 19), format="%Y-%m-%d %H:%M:%S", errors="coerce")


def bay_bbox() -> dict:
    s = pd.read_parquet(PROC / "pems_bay" / "sensors.parquet")
    lat0 = s.latitude.mean()
    dlat = MARGIN_KM / 111.32
    dlon = MARGIN_KM / (111.32 * np.cos(np.radians(lat0)))
    return {"sensor_lat": [s.latitude.min(), s.latitude.max()], "sensor_lon": [s.longitude.min(), s.longitude.max()],
            "lat": [s.latitude.min() - dlat, s.latitude.max() + dlat],
            "lon": [s.longitude.min() - dlon, s.longitude.max() + dlon], "margin_km": MARGIN_KM}


ROAD_RE = re.compile(r"\b(?:I|US|CA|SR|Hwy|Highway|State Route|Interstate)[- ]?\d+[A-Z]?\b", re.I)


CAP_RE = re.compile(r"\b[A-Z][a-zA-Z.'&-]*")


def template_signature(text: str, keep: frozenset = frozenset()) -> str:
    """Blueprint 10.6: route identifiers -> <ROAD>, digits -> 0, capitalised words -> <LOC>.
    Capitalised words in `keep` (the most frequent capitalised tokens, i.e. template words such as 'Accident',
    'Two', 'Rd') stay literal so that place names, not template words, are abstracted."""
    if not isinstance(text, str):
        return "<EMPTY>"
    t = ROAD_RE.sub("\x01", text)
    t = re.sub(r"\d+", "0", t)
    t = CAP_RE.sub(lambda m: m.group(0) if m.group(0) in keep else "\x02", t)
    t = re.sub(r"\x02(?:[\s,/-]*\x02)*", "<LOC>", t).replace("\x01", "<ROAD>")
    return re.sub(r"\s+", " ", t).strip()


def frequent_caps(texts: pd.Series, k: int = 150) -> frozenset:
    counts = texts.str.findall(CAP_RE).explode().value_counts()
    return frozenset(counts.head(k).index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunksize", type=int, default=500_000)
    ap.add_argument("--nlp-only", action="store_true", help="rebuild NLP files from the saved California parquet")
    a = ap.parse_args()
    if a.nlp_only:
        build_nlp(pd.read_parquet(CA_OUT / "ca_accidents.parquet"), None)
        return
    csvs = sorted((RAW / "us_accidents").glob("US_Accidents*.csv"))
    if not csvs:
        raise SystemExit("US Accidents CSV not found in datasets/raw/us_accidents; run download_datasets.py first")
    src = csvs[0]
    ts = np.load(PROC / "pems_bay" / "timestamps.npy")
    t_lo, t_hi = pd.Timestamp(ts[0]), pd.Timestamp(ts[-1]) + pd.Timedelta(minutes=5)  # [start, end + one step)
    bb = bay_bbox()
    log.info("source %s; PeMS-BAY period [%s, %s); bbox %s", src.name, t_lo, t_hi, bb)

    n_rows = 0
    na_counts = None
    dtypes = None
    sev_all, sev_ca, state_counts, source_counts, year_counts = {}, {}, {}, {}, {}
    id_hashes, row_hashes = [], []
    t_min, t_max, bad_start = None, None, 0
    desc_missing = desc_empty = 0
    ca_parts, cand_parts, funnel = [], [], {"ca": 0, "ca_in_period": 0, "ca_in_period_valid_coords": 0,
                                             "ca_in_period_in_bbox": 0, "ca_in_bbox_any_date": 0}
    reader = pd.read_csv(src, chunksize=a.chunksize, dtype=str, keep_default_na=True, low_memory=False)
    for i, ch in enumerate(reader):
        if dtypes is None:
            columns = ch.columns.tolist()
            probe = pd.read_csv(src, nrows=200_000, low_memory=False)
            dtypes = {c: str(t) for c, t in probe.dtypes.items()}
            na_counts = pd.Series(0, index=columns, dtype="int64")
        n_rows += len(ch)
        na_counts += ch.isna().sum()
        id_hashes.append(pd.util.hash_pandas_object(ch["ID"], index=False).to_numpy())
        row_hashes.append(pd.util.hash_pandas_object(ch.drop(columns=["ID"]), index=False).to_numpy())
        st = parse_time(ch["Start_Time"])
        bad_start += int(st.isna().sum() - ch["Start_Time"].isna().sum())
        t_min = st.min() if t_min is None else min(t_min, st.min())
        t_max = st.max() if t_max is None else max(t_max, st.max())
        desc_missing += int(ch["Description"].isna().sum())
        desc_empty += int((ch["Description"].fillna("x").str.strip() == "").sum())
        for d, s in ((sev_all, ch["Severity"]), (state_counts, ch["State"]), (source_counts, ch["Source"]),
                     (year_counts, st.dt.year.astype("Int64").astype("string"))):
            for k, v in s.value_counts(dropna=False).items():
                d[str(k)] = d.get(str(k), 0) + int(v)
        ca = ch[ch["State"] == "CA"].copy()
        funnel["ca"] += len(ca)
        for k, v in ca["Severity"].value_counts().items():
            sev_ca[str(k)] = sev_ca.get(str(k), 0) + int(v)
        ca_parts.append(ca)
        cst = parse_time(ca["Start_Time"])
        lat = pd.to_numeric(ca["Start_Lat"], errors="coerce")
        lon = pd.to_numeric(ca["Start_Lng"], errors="coerce")
        in_bb = lat.between(*bb["lat"]) & lon.between(*bb["lon"])
        in_per = (cst >= t_lo) & (cst < t_hi)
        funnel["ca_in_bbox_any_date"] += int(in_bb.sum())
        cand = ca[in_per].copy()
        cand["reject_reason"] = np.where(lat[in_per].isna() | lon[in_per].isna(), "missing_coordinates",
                                         np.where(in_bb[in_per], "", "outside_bbox_plus_2km"))
        cand_parts.append(cand)
        log.info("chunk %d: %d rows total, CA %d", i, n_rows, funnel["ca"])

    ids = np.concatenate(id_hashes)
    rows = np.concatenate(row_hashes)
    dup_id = int(len(ids) - len(np.unique(ids)))
    dup_rows = int(len(rows) - len(np.unique(rows)))

    CA_OUT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ca = pd.concat(ca_parts, ignore_index=True)
    ca.to_parquet(CA_OUT / "ca_accidents.parquet", index=False)
    cand = pd.concat(cand_parts, ignore_index=True)
    funnel["ca_in_period"] = len(cand)
    funnel["ca_in_period_valid_coords"] = int((cand.reject_reason != "missing_coordinates").sum())
    bay = cand[cand.reject_reason == ""].drop(columns="reject_reason").copy()
    funnel["ca_in_period_in_bbox"] = len(bay)

    # Parsed helper columns are ADDED; every original column is kept unchanged as text.
    for df in (cand, bay):
        df["start_local"] = parse_time(df["Start_Time"])
        df["end_local"] = parse_time(df["End_Time"])
    key = ["Start_Time", "Start_Lat", "Start_Lng", "Description"]
    bay["duplicate_of"] = ""
    dmask = bay.duplicated(subset=key, keep="first")
    first_id = bay.drop_duplicates(subset=key).set_index(key)["ID"]
    bay.loc[dmask, "duplicate_of"] = [first_id.loc[tuple(r)] for r in bay.loc[dmask, key].itertuples(index=False)]
    bay.to_parquet(OUT / "incidents_bay_2017.parquet", index=False)
    cand.to_parquet(OUT / "ca_period_candidates.parquet", index=False)

    tz = bay["Timezone"].value_counts(dropna=False).to_dict()
    dst_day = bay[(bay.start_local >= "2017-03-12 02:00") & (bay.start_local < "2017-03-12 03:00")]
    profile = {
        "source_file": src.name, "rows": n_rows, "columns": len(columns), "column_names": columns,
        "dtypes_inferred_first_200k": dtypes,
        "missing_pct": {c: round(100 * int(v) / n_rows, 4) for c, v in na_counts.items()},
        "start_time_range": [str(t_min), str(t_max)], "unparseable_start_time": bad_start,
        "description_missing": desc_missing, "description_blank": desc_empty,
        "duplicate_ids": dup_id, "duplicate_rows_excluding_id": dup_rows,
        "severity_all": dict(sorted(sev_all.items())), "severity_ca": dict(sorted(sev_ca.items())),
        "source_counts": source_counts, "year_counts": dict(sorted(year_counts.items())),
        "state_counts_top10": dict(sorted(state_counts.items(), key=lambda kv: -kv[1])[:10]),
        "pems_bay_period": [str(t_lo), str(t_hi)], "bbox": bb, "funnel": funnel,
        "bay": {"rows": len(bay), "duplicates_flagged": int(dmask.sum()), "timezone_counts": {str(k): int(v) for k, v in tz.items()},
                "severity": {str(k): int(v) for k, v in bay["Severity"].value_counts().sort_index().items()},
                "source": {str(k): int(v) for k, v in bay["Source"].value_counts().items()},
                "start_in_nonexistent_dst_hour": len(dst_day),
                "start_range": [str(bay.start_local.min()), str(bay.start_local.max())],
                "end_before_start": int((bay.end_local < bay.start_local).sum()),
                "duration_min_median": float(((bay.end_local - bay.start_local).dt.total_seconds() / 60).median())},
    }
    write_json(OUT / "accidents_profile.json", profile)
    log.info("funnel %s", funnel)
    build_nlp(ca, ts)


def build_nlp(ca: pd.DataFrame, ts: np.ndarray) -> None:
    """Severity dataset and NER annotation pool from California, holding out the PeMS-BAY test period."""
    split = json.loads((PROC / "pems_bay" / "split.json").read_text())
    test_lo = pd.Timestamp(split["test"]["input_start"])
    test_hi = pd.Timestamp(split["test"]["target_end"]) + pd.Timedelta(minutes=5)
    d = ca[["ID", "Source", "Severity", "Start_Time", "Description", "City", "County", "Street"]].copy()
    d["start_local"] = parse_time(d["Start_Time"])
    d["Description"] = d["Description"].astype("string").str.normalize("NFKC").str.replace(r"\s+", " ", regex=True).str.strip()
    d = d[d["Description"].notna() & (d["Description"] != "")]
    d["Severity"] = d["Severity"].astype(int)
    d["holdout_pems_bay_test_period"] = (d.start_local >= test_lo) & (d.start_local < test_hi)
    keep = frequent_caps(d["Description"].drop_duplicates())
    d["template_sig"] = d["Description"].map(lambda x: template_signature(x, keep))
    d["year"] = d.start_local.dt.year

    pool = d[~d.holdout_pems_bay_test_period]
    vc = pool["Severity"].value_counts().sort_index()
    mapA = {1: "Low", 2: "Low", 3: "Medium", 4: "High"}
    mapB = {1: "Low", 2: "Medium", 3: "High", 4: "High"}
    minA = pool["Severity"].map(mapA).value_counts().min()
    minB = pool["Severity"].map(mapB).value_counts().min()
    chosen = "A" if minA >= minB else "B"
    d["label_A"] = d["Severity"].map(mapA)
    d["label_B"] = d["Severity"].map(mapB)
    d["label"] = d["label_A"] if chosen == "A" else d["label_B"]

    rng = np.random.default_rng(42)
    # Random stratified 70/10/20 over the non-held-out pool.
    d["split_random"] = "holdout"
    for _, g in pool.groupby("Severity"):
        idx = rng.permutation(g.index.to_numpy())
        n = len(idx); a, b = int(0.7 * n), int(0.8 * n)
        d.loc[idx[:a], "split_random"] = "train"; d.loc[idx[a:b], "split_random"] = "val"; d.loc[idx[b:], "split_random"] = "test"
    # Template-disjoint: whole signatures go to one split (by row share).
    sigs = pool["template_sig"].value_counts()
    order = rng.permutation(sigs.index.to_numpy())
    cum = sigs.loc[order].cumsum() / sigs.sum()
    sig_split = pd.Series(np.where(cum <= 0.7, "train", np.where(cum <= 0.8, "val", "test")), index=order)
    d["split_template"] = np.where(d.holdout_pems_bay_test_period, "holdout", d["template_sig"].map(sig_split).fillna("holdout"))
    # Time split: earlier records train, later records test (quantiles of start time in the pool).
    q70, q80 = pool.start_local.quantile([0.7, 0.8])
    d["split_time"] = np.where(d.holdout_pems_bay_test_period, "holdout",
                               np.where(d.start_local < q70, "train", np.where(d.start_local < q80, "val", "test")))
    sev_dir = ANN / "severity"
    sev_dir.mkdir(parents=True, exist_ok=True)
    d.drop(columns=["Start_Time"]).to_parquet(sev_dir / "severity_dataset.parquet", index=False)
    write_json(sev_dir / "label_mapping.json", {
        "label_source": "US Accidents Severity 1-4 (traffic impact, not injury)",
        "mapping_A": mapA, "mapping_B": mapB, "chosen": chosen,
        "rule": "choose the mapping whose smallest real class has the larger support (blueprint 10.7)",
        "min_class_support": {"A": int(minA), "B": int(minB)},
        "severity_counts_pool": {int(k): int(v) for k, v in vc.items()},
        "none_class": "NOT PRESENT in US Accidents. A 'None' class must be written by the team and labelled synthetic; nothing generated here.",
        "holdout": f"records starting in the PeMS-BAY test period [{test_lo}, {test_hi}) are excluded from all NLP splits",
        "split_counts": {s: d[s].value_counts().to_dict() for s in ("split_random", "split_template", "split_time")},
        "n_templates": int(sigs.size), "seed": 42,
    })

    # NER pool: ~1,200 descriptions stratified by template signature, empty label lists.
    ner_dir = ANN / "ner"
    ner_dir.mkdir(parents=True, exist_ok=True)
    u = pool.drop_duplicates("Description")
    per_sig = max(1, 1200 // max(1, u["template_sig"].nunique()))
    u = u.sample(frac=1, random_state=42)
    samp = u[u.groupby("template_sig").cumcount() < per_sig]
    if len(samp) < 1200:
        rest = u.drop(samp.index)
        samp = pd.concat([samp, rest.sample(min(len(rest), 1200 - len(samp)), random_state=42)])
    samp = samp.sample(frac=1, random_state=42).head(1200)
    with open(ner_dir / "ner_to_annotate.jsonl", "w", encoding="utf-8") as f:
        for r in samp.itertuples():
            f.write(json.dumps({"id": r.ID, "text": r.Description, "label": [], "meta": {"template_sig": r.template_sig,
                     "source": r.Source, "severity": int(r.Severity)}}, ensure_ascii=False) + "\n")
    # Keyword frequencies (not labels) to judge whether rare entities are supported (blueprint 10.6).
    txt = u["Description"].str.lower()
    kw = {"lane_mention": r"\blanes?\b", "road_closed": r"\bclosed\b",
          "duration_like": r"\b\d+\s*(?:min|mins|minutes|hour|hours|hrs?)\b", "severity_words": r"\b(?:serious|minor|major|fatal|severe)\b",
          "slow_traffic": r"\bslow traffic\b", "blocked": r"\bblocked\b"}
    freq = {k: int(txt.str.contains(p, regex=True).sum()) for k, p in kw.items()}
    write_json(ner_dir / "pool_stats.json", {"unique_descriptions_in_pool": int(len(u)), "sampled": int(len(samp)),
               "templates_in_sample": int(samp["template_sig"].nunique()), "keyword_counts_unique_descriptions": freq,
               "note": "keyword counts are regex matches, not annotations"})
    log.info("NLP: mapping %s, NER sample %d, keyword counts %s", chosen, len(samp), freq)


if __name__ == "__main__":
    main()
