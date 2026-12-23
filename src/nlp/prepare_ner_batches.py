"""Create the NER annotation batches (blueprint 10.6, process steps 1-4) from datasets/annotations/ner/ner_to_annotate.jsonl.

Each record gets meta.template_group (coarse sentence template, used for the template-disjoint split) and "suggested"
(rule pre-fill, NOT gold). Records are interleaved across template groups so every batch is varied.

    python -m src.nlp.prepare_ner_batches                      # b0 calibration 50, b1 double 150, b2 main 3 x ~267, b9 reserve
    python -m src.nlp.prepare_ner_batches --from-text my.txt --name b3_out_of_template
                                                               # one hand-written report per line -> a batch file
Existing batch files are never overwritten (annotation work may depend on them) unless --force is given.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from src.nlp.ner_common import ANN_DIR, read_jsonl, template_group, write_jsonl
from src.nlp.ner_rules import rule_spans

BATCHES = ANN_DIR / "batches"
SIZES = [("b0_calibration_50", 50), ("b1_double_150", 150), ("b2_main_part1", 267), ("b2_main_part2", 267),
         ("b2_main_part3", 266)]  # the rest -> b9_reserve


def enrich(r: dict) -> dict:
    r = dict(r)
    r["label"] = []
    r["meta"] = dict(r.get("meta") or {}, template_group=template_group(r["text"]))
    r["suggested"] = rule_spans(r["text"])
    return r


def interleave(rows: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        groups[r["meta"]["template_group"]].append(r)
    for g in groups.values():
        rng.shuffle(g)
    keys = list(groups)
    rng.shuffle(keys)
    out, k = [], 0
    while len(out) < len(rows):  # round-robin: each pass takes one record from every group that still has some
        for g in keys:
            if k < len(groups[g]):
                out.append(groups[g][k])
        k += 1
    return out


def new_template_batch(n: int, seed: int) -> list[dict]:
    """n fresh descriptions from the California pool whose coarse template appears nowhere in the 1,200-record pool,
    one per template. The PeMS-BAY test period stays held out (severity_dataset.parquet flag), duplicates are dropped."""
    import pandas as pd

    sev = pd.read_parquet(ANN_DIR.parent / "severity" / "severity_dataset.parquet",
                          columns=["ID", "Source", "Severity", "Description", "holdout_pems_bay_test_period"])
    sev = sev[~sev["holdout_pems_bay_test_period"]].drop_duplicates("Description")
    pool = read_jsonl(ANN_DIR / "ner_to_annotate.jsonl")
    used_ids = {r["id"] for r in pool}
    used_groups = {template_group(r["text"]) for r in pool}
    sev = sev[~sev["ID"].isin(used_ids)].sample(frac=1, random_state=seed)
    out, seen = [], set(used_groups)
    for r in sev.itertuples():
        g = template_group(r.Description)
        if g in seen:
            continue
        seen.add(g)
        out.append(enrich({"id": r.ID, "text": r.Description,
                           "meta": {"source": r.Source, "severity": int(r.Severity), "new_template": True}}))
        if len(out) >= n:
            break
    return out


def guard(path: Path, force: bool) -> None:
    if path.exists() and not force:
        raise SystemExit(f"{path} already exists; refusing to overwrite annotation batches (use --force only if no one has started)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--from-text", help="text file, one report per line, to turn into a batch (e.g. out-of-template test)")
    ap.add_argument("--name", default="b3_out_of_template")
    ap.add_argument("--new-templates", type=int, help="draw this many fresh descriptions with unseen templates into a batch")
    a = ap.parse_args()
    BATCHES.mkdir(parents=True, exist_ok=True)

    if a.new_templates:
        rows = new_template_batch(a.new_templates, a.seed)
        out = BATCHES / f"b4_new_templates_{len(rows)}.jsonl"
        guard(out, a.force)
        write_jsonl(out, rows)
        print(f"{out}: {len(rows)} records, each a sentence template not present in the 1,200-record pool")
        return

    if a.from_text:
        lines = [l.strip() for l in Path(a.from_text).read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [enrich({"id": f"{a.name}-{i:03d}", "text": t, "meta": {"source": "hand-written"}}) for i, t in enumerate(lines, 1)]
        out = BATCHES / f"{a.name}.jsonl"
        guard(out, a.force)
        write_jsonl(out, rows)
        print(f"{out}: {len(rows)} records")
        return

    pool = [enrich(r) for r in read_jsonl(ANN_DIR / "ner_to_annotate.jsonl")]
    order = interleave(pool, a.seed)
    plan, i = [], 0
    for name, n in SIZES:
        plan.append((name, order[i:i + n]))
        i += n
    plan.append((f"b9_reserve_{len(order) - i}", order[i:]))
    for name, _ in plan:
        guard(BATCHES / f"{name}.jsonl", a.force)
    summary = {}
    for name, rows in plan:
        write_jsonl(BATCHES / f"{name}.jsonl", rows)
        summary[name] = {"records": len(rows), "template_groups": len({r["meta"]["template_group"] for r in rows}),
                         "suggested_spans": sum(len(r["suggested"]) for r in rows)}
    (BATCHES / "batches_summary.json").write_text(json.dumps({"seed": a.seed, "pool": len(pool), "batches": summary}, indent=2),
                                                  encoding="utf-8")
    for k, v in summary.items():
        print(k, v)


if __name__ == "__main__":
    main()
