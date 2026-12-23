"""Inter-annotator agreement for the NER batches (blueprint 10.6, step 2).

    python -m src.nlp.ner_agreement done/b1_double_150__Aryan.jsonl done/b1_double_150__Akshay.jsonl [more files ...]

For every pair of files: entity-level exact-match F1 using the first file as reference (F1 is symmetric under swapping;
precision and recall swap), overall and per label, on records marked Done by both annotators. Writes a disagreement
report for adjudication to datasets/annotations/ner/agreement/<batch>__<A>_vs_<B>.md and prints a summary.
Relative paths are resolved against datasets/annotations/ner/.
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.nlp.ner_common import ANN_DIR, LABELS, entity_scores, is_gold, read_jsonl, span_set

ROOT = Path(__file__).resolve().parents[2]


def resolve(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() or q.exists() else ANN_DIR / p


def who(rows: list[dict], path: Path) -> str:
    names = {str((r.get("annotation") or {}).get("annotator", "")).strip() for r in rows} - {""}
    return names.pop() if len(names) == 1 else path.stem.split("__")[-1]


def _cohens_kappa(seq_a: list[str], seq_b: list[str]) -> float:
    n = len(seq_a)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(seq_a, seq_b)) / n
    ca, cb = Counter(seq_a), Counter(seq_b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def _spans_to_token_tags(doc, spans: list) -> tuple[list[str], list[str]]:
    bio = ["O"] * len(doc)
    coarse = ["O"] * len(doc)
    for s, e, lab in sorted(spans):
        s_i, e_i, lab_s = int(s), int(e), str(lab)
        first = True
        for ti, tok in enumerate(doc):
            ts, te = tok.idx, tok.idx + len(tok)
            if te <= s_i or ts >= e_i:
                continue
            bio[ti] = f"B-{lab_s}" if first else f"I-{lab_s}"
            coarse[ti] = lab_s
            first = False
    return bio, coarse


def token_kappas(texts: list[str], spans_a: list[list], spans_b: list[list]) -> dict:
    """Compute token-level Cohen's kappa (both BIO tags and coarse entity labels) using spaCy blank en tokenization."""
    import spacy

    nlp = spacy.blank("en")
    bio_a, bio_b, crs_a, crs_b = [], [], [], []
    for text, sa, sb in zip(texts, spans_a, spans_b):
        doc = nlp.make_doc(text)
        ba, ca = _spans_to_token_tags(doc, sa)
        bb, cb = _spans_to_token_tags(doc, sb)
        bio_a.extend(ba)
        bio_b.extend(bb)
        crs_a.extend(ca)
        crs_b.extend(cb)
    return {
        "total_tokens": len(bio_a),
        "token_bio_kappa": round(float(_cohens_kappa(bio_a, bio_b)), 4),
        "token_label_kappa": round(float(_cohens_kappa(crs_a, crs_b)), 4),
    }


def bootstrap_entity_f1_ci(spans_a: list[list], spans_b: list[list], n_boot: int = 2000, seed: int = 0) -> list[float]:
    """Record-level bootstrap 95% confidence interval for overall exact-match entity F1."""
    n = len(spans_a)
    if n == 0:
        return [float("nan"), float("nan")]
    tp = np.empty(n, dtype=np.int64)
    fp = np.empty(n, dtype=np.int64)
    fn = np.empty(n, dtype=np.int64)
    for i, (ga, gb) in enumerate(zip(spans_a, spans_b)):
        sa, sb = span_set(ga), span_set(gb)
        tp[i] = len(sa & sb)
        fp[i] = len(sb - sa)
        fn[i] = len(sa - sb)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    tp_b = tp[idx].sum(axis=1)
    fp_b = fp[idx].sum(axis=1)
    fn_b = fn[idx].sum(axis=1)
    denom = 2 * tp_b + fp_b + fn_b
    f1_b = np.where(denom > 0, (2.0 * tp_b) / np.maximum(denom, 1), 1.0)
    lo, hi = np.percentile(f1_b, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=str(ANN_DIR / "agreement"))
    ap.add_argument("--write-report", action="store_true", help="also write results/ner/iaa_metrics.json and iaa_results.md")
    a = ap.parse_args()
    data = {}
    for f in a.files:
        p = resolve(f)
        rows = read_jsonl(p)
        data[who(rows, p)] = ({r["id"]: r for r in rows if is_gold(r)}, p)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    report_lines = [
        "# NER Inter-Annotator Agreement (Blind Dual-Annotation)",
        "",
    ]
    for (na, (A, pa)), (nb, (B, _)) in itertools.combinations(data.items(), 2):
        ids = sorted(set(A) & set(B))
        if not ids:
            print(f"{na} vs {nb}: no records marked Done by both")
            continue
        texts = [A[i]["text"] for i in ids]
        sa = [A[i]["label"] for i in ids]
        sb = [B[i]["label"] for i in ids]
        sc = entity_scores(sa, sb)
        exact = sum(span_set(x) == span_set(y) for x, y in zip(sa, sb))
        tk = token_kappas(texts, sa, sb)
        ci95 = bootstrap_entity_f1_ci(sa, sb)
        pair_key = f"{na} vs {nb}"
        summary[pair_key] = {
            "records": len(ids),
            "identical_records": exact,
            "entity_f1_ci95": ci95,
            **tk,
            "f1": {k: round(v["f1"], 4) for k, v in sc.items()},
            "support_ref": {k: v["support"] for k, v in sc.items()},
        }
        batch = pa.stem.split("__")[0]
        md = [
            f"# Disagreements — {batch}: {na} vs {nb}",
            "",
            f"{len(ids)} records done by both ({tk['total_tokens']} tokens); identical span sets in {exact}. "
            f"Entity F1 overall {sc['ALL']['f1']:.4f} (95% CI [{ci95[0]:.4f}, {ci95[1]:.4f}]). "
            f"Token BIO Cohen's κ = {tk['token_bio_kappa']:.4f}; coarse-label Cohen's κ = {tk['token_label_kappa']:.4f}.",
            "",
            "| Label | F1 | support (" + na + ") |",
            "|---|---|---|",
        ]
        md += [f"| {k} | {sc[k]['f1']:.4f} | {sc[k]['support']} |" for k in ["ALL"] + LABELS]
        md += ["", "Resolve each record below, then save the agreed version (same JSONL format, annotator = 'adjudicated') "
               "into `datasets/annotations/ner/adjudicated/`.", ""]
        for i in ids:
            ga, gb = span_set(A[i]["label"]), span_set(B[i]["label"])
            if ga == gb:
                continue
            t = A[i]["text"]
            fmt = lambda S: "; ".join(f"{l} “{t[s:e]}”" for s, e, l in sorted(S)) or "—"
            md += [f"### {i}", "", f"> {t}", "", f"- only {na}: {fmt(ga - gb)}", f"- only {nb}: {fmt(gb - ga)}", ""]
        path = out / f"{batch}__{na}_vs_{nb}.md"
        path.write_text("\n".join(md), encoding="utf-8")
        print(
            f"{na} vs {nb}: {len(ids)} records ({tk['total_tokens']} tokens), identical {exact}, "
            f"entity F1 {sc['ALL']['f1']:.4f} [{ci95[0]:.4f}, {ci95[1]:.4f}], "
            f"BIO kappa {tk['token_bio_kappa']:.4f}, label kappa {tk['token_label_kappa']:.4f} -> {path}"
        )
        report_lines += [
            f"## {batch}: {pair_key}",
            "",
            f"- Dual-annotated records: **{len(ids)}** ({tk['total_tokens']} tokens)",
            f"- Exact record-level agreement: **{exact}/{len(ids)}** ({exact / len(ids):.1%})",
            f"- Overall exact-match entity F1: **{sc['ALL']['f1']:.4f}** (95% bootstrap CI `[{ci95[0]:.4f}, {ci95[1]:.4f}]`)",
            f"- Token-level BIO Cohen's κ: **{tk['token_bio_kappa']:.4f}**",
            f"- Token-level coarse-label Cohen's κ: **{tk['token_label_kappa']:.4f}**",
            "",
            f"| Label | Exact-match F1 | Support ({na}) |",
            "|---|---|---|",
        ]
        report_lines += [f"| {k} | {sc[k]['f1']:.4f} | {sc[k]['support']} |" for k in ["ALL"] + LABELS]
        report_lines.append("")

    first_batch = next(iter(data.values()))[1].stem.split("__")[0]
    (out / f"{first_batch}__summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if a.write_report:
        res_dir = ROOT / "results" / "ner"
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / "iaa_metrics.json").write_text(json.dumps({"batch": first_batch, "pairs": summary}, indent=2), encoding="utf-8")
        (res_dir / "iaa_results.md").write_text("\n".join(report_lines), encoding="utf-8")
        print(f"Wrote {res_dir / 'iaa_metrics.json'} and {res_dir / 'iaa_results.md'}")


if __name__ == "__main__":
    main()
