"""Check one or more annotation exports before they are used (completeness, span rules, flags, labels).

    python -m src.nlp.ner_check_export done/b0_calibration_50__aryan.jsonl [more files]

Relative paths are resolved against datasets/annotations/ner/. Nothing is changed; problems are only reported.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from src.nlp.ner_common import ANN_DIR, LABELS, check_spans, is_gold, read_jsonl, span_set


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    for f in a.files:
        p = Path(f) if Path(f).exists() else ANN_DIR / f
        rows = read_jsonl(p)
        done = [r for r in rows if is_gold(r)]
        names = Counter(str((r.get("annotation") or {}).get("annotator", "")).strip() for r in rows)
        bad = [(r["id"], e) for r in done for e in check_spans(r["text"], r["label"])]
        flagged = [r for r in rows if (r.get("annotation") or {}).get("flag")]
        changed = [r for r in done if span_set(r["label"]) != span_set(r.get("suggested") or [])]
        labels = Counter(l for r in done for _, _, l in r["label"])
        print(f"== {p.name}")
        print(f"   annotator: {', '.join(f'{k} ({v})' for k, v in names.items())}")
        print(f"   done: {len(done)} of {len(rows)} records" + ("" if len(done) == len(rows) else
              f"  -> not done: {', '.join(r['id'] for r in rows if not is_gold(r))}"))
        print(f"   records you changed from the suggestion: {len(changed)} of {len(done)}")
        print("   entities per label: " + ", ".join(f"{l} {labels.get(l, 0)}" for l in LABELS))
        print(f"   span-rule problems: {len(bad)}")
        for i, e in bad:
            print(f"     {i}: {e}")
        from datetime import datetime

        ts = sorted(datetime.fromisoformat(str(r["annotation"]["time"]).rstrip("Z")) for r in done if (r.get("annotation") or {}).get("time"))
        gaps = sorted((b - x).total_seconds() for x, b in zip(ts, ts[1:]))
        if gaps:
            med = gaps[len(gaps) // 2]
            print(f"   pace: median {med:.0f} s per record, {sum(g < 3 for g in gaps)} records done under 3 s after the previous one"
                  + ("  -> WARNING: too fast to read and check each sentence (aim for 15-30 s)" if med < 5 else ""))
        dur = [(r["id"], r["text"][s:e]) for r in done for s, e, l in r["label"] if l == "DURATION"]
        for i, d in dur:
            print(f"   DURATION check {i}: '{d}' (guideline: a tow truck's ETA is not an incident duration)")
        print(f"   flagged: {len(flagged)}")
        for r in flagged:
            c = (r.get("annotation") or {}).get("comment") or ""
            print(f"     {r['id']}: {r['text'][:90]}" + (f"  [comment: {c}]" if c else ""))


if __name__ == "__main__":
    main()
