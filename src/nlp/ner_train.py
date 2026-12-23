"""Train and evaluate the spaCy NER (blueprint 10.6): rules only / statistical / rules + statistical, and a learning curve.

    python -m src.nlp.ner_train --split template            # main run (template-disjoint test = the honest score)
    python -m src.nlp.ner_train --split random              # comparison split
    python -m src.nlp.ner_train --split template --curve    # learning curve at 10/25/50/75/100 % of train
Needs the DocBin files from `python -m src.nlp.ner_build_gold`. CPU only (tok2vec config experiments/ner/ner_tok2vec.cfg).
Scores are exact-match entity precision/recall/F1 on the gold character spans, overall and per label; the number of gold
spans that could not be aligned to spaCy tokens is reported next to them (from gold_summary.json).
Outputs: models/ner/<split>/frac<p>/model-best, results/ner/metrics_<split>.json and results/ner/ner_results_<split>.md.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from src.nlp.ner_common import ANN_DIR, LABELS, entity_scores, read_jsonl
from src.nlp.ner_rules import register_spacy_component, rule_spans

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments" / "ner" / "ner_tok2vec.cfg"


def predict(nlp, rows) -> list[list]:
    out = []
    for doc in nlp.pipe([r["text"] for r in rows]):
        out.append([[e.start_char, e.end_char, e.label_] for e in doc.ents])
    return out


def fmt(sc: dict) -> dict:
    return {k: {m: (round(v[m], 4) if v[m] == v[m] else None) for m in ("precision", "recall", "f1")} | {"support": v["support"]}
            for k, v in sc.items()}


def train_one(split_dir: Path, out_dir: Path, frac: float, seed: int, max_steps: int | None) -> Path:
    from spacy.cli.train import train as spacy_train
    from spacy.tokens import DocBin
    import spacy

    train_path = split_dir / "train.spacy"
    if frac < 1.0:
        docs = list(DocBin().from_disk(train_path).get_docs(spacy.blank("en").vocab))
        random.Random(seed).shuffle(docs)
        sub = DocBin(docs=docs[: max(1, round(frac * len(docs)))])
        train_path = out_dir / "train_subset.spacy"
        out_dir.mkdir(parents=True, exist_ok=True)
        sub.to_disk(train_path)
    overrides = {"paths.train": str(train_path), "paths.dev": str(split_dir / "dev.spacy"), "system.seed": seed}
    if max_steps:
        overrides["training.max_steps"] = max_steps
    if (out_dir / "model-best").exists():
        shutil.rmtree(out_dir / "model-best")
    spacy_train(CONFIG, out_dir, overrides=overrides)
    return out_dir / "model-best"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["template", "random"], default="template")
    ap.add_argument("--ann-dir", default=str(ANN_DIR))
    ap.add_argument("--models", default=str(ROOT / "models" / "ner"))
    ap.add_argument("--results", default=str(ROOT / "results" / "ner"))
    ap.add_argument("--curve", action="store_true", help="also train on 10/25/50/75 percent of the training set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None, help="override training.max_steps (smoke tests only)")
    a = ap.parse_args()
    import spacy

    register_spacy_component()
    gold_dir = Path(a.ann_dir) / "gold"
    split_dir = gold_dir / "spacy" / a.split
    test_rows = read_jsonl(gold_dir / "splits" / a.split / "test.jsonl")
    ood_path = gold_dir / "splits" / "ood.jsonl"
    ood_rows = read_jsonl(ood_path) if ood_path.exists() else []
    summary = json.loads((gold_dir / "gold_summary.json").read_text(encoding="utf-8"))
    gold_spans = [r["label"] for r in test_rows]

    fracs = [0.1, 0.25, 0.5, 0.75, 1.0] if a.curve else [1.0]
    metrics = {"split": a.split, "test_records": len(test_rows), "ood_records": len(ood_rows),
               "gold_spans_not_aligned_to_tokens": {k: v["dropped_or_trimmed"] for k, v in summary["docbin"].items()},
               "under_supported_labels": summary["under_supported_labels"], "rows": {}, "learning_curve": {}}
    metrics["rows"]["rules only"] = {"test": fmt(entity_scores(gold_spans, [rule_spans(r["text"]) for r in test_rows]))}
    if ood_rows:
        metrics["rows"]["rules only"]["ood"] = fmt(entity_scores([r["label"] for r in ood_rows], [rule_spans(r["text"]) for r in ood_rows]))
    for frac in fracs:
        model_dir = train_one(split_dir, Path(a.models) / a.split / f"frac{int(frac * 100)}", frac, a.seed, a.max_steps)
        nlp = spacy.load(model_dir)
        sc = entity_scores(gold_spans, predict(nlp, test_rows))
        metrics["learning_curve"][f"{int(frac * 100)}%"] = round(sc["ALL"]["f1"], 4)
        if frac == 1.0:
            metrics["rows"]["statistical"] = {"test": fmt(sc)}
            hybrid = spacy.load(model_dir)
            hybrid.add_pipe("traffic_rules", before="ner")
            metrics["rows"]["rules + statistical"] = {"test": fmt(entity_scores(gold_spans, predict(hybrid, test_rows)))}
            if ood_rows:
                og = [r["label"] for r in ood_rows]
                metrics["rows"]["statistical"]["ood"] = fmt(entity_scores(og, predict(nlp, ood_rows)))
                metrics["rows"]["rules + statistical"]["ood"] = fmt(entity_scores(og, predict(hybrid, ood_rows)))

    res = Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    (res / f"metrics_{a.split}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    md = [f"# NER results — {a.split} split", "", f"Test records: {len(test_rows)}; out-of-template records: {len(ood_rows)}. "
          f"Exact-match entity scores on gold character spans. Under-supported labels (< 50 gold entities): "
          f"{', '.join(metrics['under_supported_labels']) or 'none'}.", "",
          "| Pipeline | Set | P | R | F1 | " + " | ".join(f"F1 {l}" for l in LABELS) + " |",
          "|---|---|---|---|---|" + "---|" * len(LABELS)]
    f = lambda x: "—" if x is None else f"{x:.3f}"
    for name, sets in metrics["rows"].items():
        for set_name, sc in sets.items():
            md.append(f"| {name} | {set_name} | {f(sc['ALL']['precision'])} | {f(sc['ALL']['recall'])} | {f(sc['ALL']['f1'])} | "
                      + " | ".join(f"{f(sc[l]['f1'])} ({sc[l]['support']})" for l in LABELS) + " |")
    if a.curve:
        md += ["", "Learning curve (statistical, test F1): " + ", ".join(f"{k} {v:.3f}" for k, v in metrics["learning_curve"].items())]
    (res / f"ner_results_{a.split}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
