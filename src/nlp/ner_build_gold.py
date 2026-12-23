"""Merge finished annotation into the gold set, split it, and convert it to spaCy DocBin files (blueprint 10.6).

    python -m src.nlp.ner_build_gold [--ann-dir datasets/annotations/ner] [--seed 0]

Inputs (under --ann-dir):
  done/*.jsonl          exports from tools/ner_annotator.html (one file per batch and annotator)
  adjudicated/*.jsonl   agreed versions of disagreements; these take precedence
Rules: only records marked Done by a named annotator are used. A record done by several annotators is gold only if they
agree exactly or an adjudicated version exists; otherwise it is listed as "needs adjudication" and left out. Records
whose spans break the guideline's span rules are left out and listed.
Outputs (under --ann-dir/gold/):
  gold.jsonl, gold_summary.json (counts per label, exclusions, under-supported labels)
  spacy/template/{train,dev,test}.spacy  template-disjoint split (GroupShuffleSplit by meta.template_group, 70/10/20)
  spacy/random/{train,dev,test}.spacy    random split for comparison
  spacy/ood.spacy                         hand-written out-of-template records (meta.source == "hand-written"), test only
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.nlp.ner_common import ANN_DIR, LABELS, check_spans, is_gold, read_jsonl, span_set, template_group, write_jsonl

UNDER_SUPPORTED = 50  # blueprint: a label with fewer instances is reported as under-supported


def collect(ann_dir: Path):
    versions = defaultdict(list)
    for f in sorted((ann_dir / "done").glob("*.jsonl")):
        for r in read_jsonl(f):
            if is_gold(r):
                versions[r["id"]].append(r)
    adjudicated = {}
    for f in sorted((ann_dir / "adjudicated").glob("*.jsonl")):
        for r in read_jsonl(f):
            adjudicated[r["id"]] = r
    gold, excluded = [], []
    for i in sorted(set(versions) | set(adjudicated)):
        if i in adjudicated:
            r = adjudicated[i]
        else:
            vs = versions[i]
            if len({frozenset(span_set(v["label"])) for v in vs}) > 1:
                excluded.append({"id": i, "reason": "needs adjudication",
                                 "annotators": [v["annotation"]["annotator"] for v in vs]})
                continue
            r = vs[0]
        errs = check_spans(r["text"], r["label"])
        if errs:
            excluded.append({"id": i, "reason": "; ".join(errs)})
            continue
        r = dict(r)
        r["meta"] = dict(r.get("meta") or {})
        r["meta"].setdefault("template_group", template_group(r["text"]))
        gold.append(r)
    return gold, excluded


def to_docbin(rows, path: Path, nlp) -> dict:
    from spacy.tokens import DocBin

    db, dropped, kept = DocBin(), [], 0
    for r in rows:
        doc = nlp.make_doc(r["text"])
        ents = []
        for s, e, lab in r["label"]:
            sp = doc.char_span(s, e, label=lab, alignment_mode="contract")
            if sp is None or sp.end_char != e or sp.start_char != s:
                dropped.append({"id": r["id"], "span": r["text"][s:e], "label": lab})  # tokenisation does not align
                if sp is None:
                    continue
            ents.append(sp)
        doc.ents = ents
        kept += len(ents)
        db.add(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    db.to_disk(path)
    return {"docs": len(rows), "entities": kept, "dropped_or_trimmed": len(dropped), "dropped_examples": dropped[:10]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-dir", default=str(ANN_DIR))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ann = Path(a.ann_dir)
    gold, excluded = collect(ann)
    if not gold:
        raise SystemExit(f"no gold records yet: export finished batches from the annotation tool into {ann / 'done'}")
    out = ann / "gold"
    write_jsonl(out / "gold.jsonl", gold)

    ood = [r for r in gold if r["meta"].get("source") == "hand-written"]
    main_rows = [r for r in gold if r["meta"].get("source") != "hand-written"]
    rng = np.random.default_rng(a.seed)
    # template-disjoint: shuffle template groups, assign whole groups to test (20 %), dev (10 %), train (rest) by record count
    groups = defaultdict(list)
    for r in main_rows:
        groups[r["meta"]["template_group"]].append(r)
    keys = list(groups)
    rng.shuffle(keys)
    n, split_t, acc = len(main_rows), {"test": [], "dev": [], "train": []}, 0
    for k in keys:
        part = "test" if acc < 0.2 * n else "dev" if acc < 0.3 * n else "train"
        split_t[part] += groups[k]
        acc += len(groups[k])
    # random split with the same proportions
    idx = rng.permutation(n)
    n_te, n_dev = round(0.2 * n), round(0.1 * n)
    split_r = {"test": [main_rows[i] for i in idx[:n_te]], "dev": [main_rows[i] for i in idx[n_te:n_te + n_dev]],
               "train": [main_rows[i] for i in idx[n_te + n_dev:]]}

    import spacy

    nlp = spacy.blank("en")
    conv = {}
    for kind, sp in (("template", split_t), ("random", split_r)):
        for part, rows in sp.items():
            conv[f"{kind}/{part}"] = to_docbin(rows, out / "spacy" / kind / f"{part}.spacy", nlp)
            write_jsonl(out / "splits" / kind / f"{part}.jsonl", rows)
    if ood:
        conv["ood"] = to_docbin(ood, out / "spacy" / "ood.spacy", nlp)
        write_jsonl(out / "splits" / "ood.jsonl", ood)

    counts = Counter(l for r in gold for _, _, l in r["label"])
    overlap = {g for g in {r["meta"]["template_group"] for r in split_t["train"]}} & {r["meta"]["template_group"] for r in split_t["test"]}
    summary = {"gold_records": len(gold), "out_of_template_records": len(ood),
               "annotators": dict(Counter(str((r.get("annotation") or {}).get("annotator")) for r in gold)),
               "entities_per_label": {l: counts.get(l, 0) for l in LABELS},
               "under_supported_labels": [l for l in LABELS if counts.get(l, 0) < UNDER_SUPPORTED],
               "excluded": excluded, "split_sizes": {k: {p: len(v) for p, v in s.items()} for k, s in (("template", split_t), ("random", split_r))},
               "template_groups_shared_by_train_and_test": len(overlap), "docbin": conv}
    (out / "gold_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("gold_records", "entities_per_label", "under_supported_labels", "split_sizes",
                                              "template_groups_shared_by_train_and_test")}, indent=1))
    print(f"excluded: {len(excluded)} (see {out / 'gold_summary.json'})")


if __name__ == "__main__":
    main()
