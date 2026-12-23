"""Shared helpers for the NER stage: labels, JSONL I/O, span checks, template groups and entity-level scoring.

Record format (doccano-style, also what tools/ner_annotator writes):
    {"id": "A-123", "text": "...", "label": [[start, end, "ROAD"], ...],
     "meta": {...}, "suggested": [[s, e, L], ...],            # rule pre-fill, NOT gold
     "annotation": {"annotator": "Aryan", "reviewed": true, "time": "...", "edited": 2, "flag": false, "comment": ""}}
Only records with annotation.reviewed == true and a non-empty annotator are ever used as gold.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

LABELS = ["ROAD", "LOC", "INCIDENT", "SEVERITY", "DURATION", "LANES"]
ANN_DIR = Path(__file__).resolve().parents[2] / "datasets" / "annotations" / "ner"


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def template_group(text: str) -> str:
    """Coarse sentence template: digits -> 0, every capitalised / numeric / hyphenated token -> <X> (runs collapsed).
    About 380 groups over the 1,200-description pool; used for the template-disjoint split."""
    t = re.sub(r"\d+", "0", text)
    out = []
    for w in re.findall(r"[A-Za-z0-9\-/\.']+|[^\sA-Za-z0-9]", t):
        x = "<X>" if (w[:1].isupper() or w[:1].isdigit() or "-" in w) and w.lower() not in {"accident", "right", "left"} else w.lower()
        if not (out and out[-1] == "<X>" and x == "<X>"):
            out.append(x)
    return " ".join(out)


def check_spans(text: str, spans) -> list[str]:
    """Problems with a span list: out of range, unknown label, leading/trailing space or punctuation, overlaps."""
    errs = []
    prev_end = -1
    for s, e, lab in sorted(spans):
        if lab not in LABELS:
            errs.append(f"unknown label {lab}")
        if not (0 <= s < e <= len(text)):
            errs.append(f"span {s}-{e} out of range")
            continue
        piece = text[s:e]
        if piece != piece.strip() or piece[-1:] in ".,;:":
            errs.append(f"span {s}-{e} '{piece}' has leading/trailing space or punctuation")
        if s < prev_end:
            errs.append(f"span {s}-{e} overlaps the previous span")
        prev_end = max(prev_end, e)
    return errs


def is_gold(r: dict) -> bool:
    a = r.get("annotation") or {}
    return bool(a.get("reviewed")) and bool(str(a.get("annotator", "")).strip())


def span_set(spans) -> set:
    return {(int(s), int(e), str(l)) for s, e, l in spans}


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if (tp + fp and tp + fn and p + r) else float("nan")
    return {"precision": p, "recall": r, "f1": f, "support": tp + fn}


def entity_scores(gold_rows: list[list], pred_rows: list[list]) -> dict:
    """Exact-match entity-level scores (same start, end and label), overall and per label."""
    c = Counter()
    for g, p in zip(gold_rows, pred_rows):
        G, P = span_set(g), span_set(p)
        for lab in LABELS + ["ALL"]:
            gs = G if lab == "ALL" else {x for x in G if x[2] == lab}
            ps = P if lab == "ALL" else {x for x in P if x[2] == lab}
            c[(lab, "tp")] += len(gs & ps)
            c[(lab, "fp")] += len(ps - gs)
            c[(lab, "fn")] += len(gs - ps)
    return {lab: prf(c[(lab, "tp")], c[(lab, "fp")], c[(lab, "fn")]) for lab in ["ALL"] + LABELS}
