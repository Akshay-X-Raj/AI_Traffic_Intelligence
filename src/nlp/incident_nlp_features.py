"""Per-incident NLP features for the PeMS-BAY 2017 incidents (blueprint 12.4-12.5), from the NER model.

For each mapped incident description (datasets/processed/incidents_bay_2017): run the hybrid NER (the team-annotated
statistical model models/ner/template/frac100/model-best with the rule component in front) and derive
  type_accident  1 if an INCIDENT entity is a collision word (accident, crash, collision, TC ...)
  type_other     1 if an INCIDENT entity is a non-collision event (stalled vehicle, debris, roadwork, hazard ...)
  lanes_blocked  min(lanes blocked, 4) / 4 from the LANES entities (number word or digit, or right/left/center/#n = 1 lane;
                 "all lanes" = 4; shoulder-only = 0; a "re-opened" status = 0)
  road_closed    1 if a LANES entity states a closure ("road closed", "closed", "closure")
  duration_min   stated duration from a DURATION entity, if any (none expected in this data)
Output: datasets/processed/incidents_bay_2017/incident_nlp_ner.parquet (one row per incident, with the entity texts).

    python -m src.nlp.incident_nlp_features
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd

import src.nlp  # noqa: F401  (blocks torch)
from src.nlp.ner_rules import register_spacy_component

ROOT = Path(__file__).resolve().parents[2]
INC = ROOT / "datasets" / "processed" / "incidents_bay_2017"
MODEL = ROOT / "models" / "ner" / "template" / "frac100" / "model-best"

COLLISION = re.compile(r"\b(accident|crash|collision|tc|trfc collision|hit and run|pile-?up|rollover|overturned|jackknifed)\b", re.I)
OTHER = re.compile(r"\b(stall|disabled|debris|construction|road ?work|recovery work|repairs?|hazard|obstruction|spill|fire|"
                   r"animal|boulder|ice|police|wrong[- ]way|vehicle on)\w*", re.I)
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "all": 4, "single": 1}
CLOSURE = re.compile(r"\b(closed|closure|closures)\b", re.I)


RAMP = re.compile(r"\b(?:on|off)[- ]?ramps?\b|\bramps?\b", re.I)
STATUS = re.compile(r"\b(?:blocked|closed|closure|closures|re-?opened|open)\b", re.I)
X_OF_Y_LANES = re.compile(
    r"\b(\d+|one|two|three|four|five|single)\s+of\s+(?:the\s+)?(?:\d+|one|two|three|four|five)\b",
    re.I,
)
LANES_ID_LIST = re.compile(
    r"\blanes?\s+#?\d+(?:\s*(?:,|&|/|\band\b)\s*(?:and\s+)?#?\d+)+",
    re.I,
)
LANE_ID = re.compile(
    r"\blane\s*#?\s*\d+\b|#\d+|\b(?:1st|2nd|3rd|[4-9]th|first|second|third|fourth)\b",
    re.I,
)
LANE_COUNT = re.compile(
    r"\b(\d+|one|two|three|four|five|single)\s+(?:[a-z]+\s+){0,2}lanes?\b",
    re.I,
)


def _split_clauses(s: str) -> list[str]:
    """Unescape HTML entities and split multi-status clauses without breaking lane lists or coordinate adjectives."""
    txt = html.unescape(s)
    out: list[str] = []
    for piece in txt.split(";"):
        start = 0
        for m in re.finditer(r",|\band\b", piece, flags=re.I):
            left = piece[start:m.start()]
            right = piece[m.end():]
            if STATUS.search(left) and STATUS.search(right):
                out.append(left.strip())
                start = m.end()
        tail = piece[start:].strip()
        if tail:
            out.append(tail)
    return out


def lanes_from(spans: list[str]) -> tuple[float, int]:
    lanes, closed = 0, 0
    for s in spans:
        for clause in _split_clauses(s):
            low = clause.lower()
            if not low:
                continue
            if re.search(r"re-?opened|\bopen\b", low):
                continue                                 # status back to normal (this clause only)
            if CLOSURE.search(low) and not re.search(r"\b(lanes?|shoulders?)\b", low):
                if not RAMP.search(low):
                    closed = 1                           # full road closure (exclude ramp closures)
                continue
            if CLOSURE.search(low) and re.search(r"\ball lanes\b", low):
                closed = 1
            if re.search(r"\blanes?\b", low):
                if re.search(r"\ball lanes\b", low):
                    lanes += 4
                    continue
                n = 0
                m_of = X_OF_Y_LANES.search(low)
                if m_of:
                    w = m_of.group(1)
                    n = NUM.get(w, int(w) if w.isdigit() and int(w) <= 6 else 1)
                else:
                    m_list = LANES_ID_LIST.search(low)
                    if m_list:
                        n = len(re.findall(r"\d+", m_list.group(0)))
                    else:
                        ids = LANE_ID.findall(low)
                        if ids:
                            n = len(ids)
                        else:
                            for w in LANE_COUNT.findall(low):
                                n += NUM.get(w, int(w) if w.isdigit() and int(w) <= 6 else 1)
                n = max(n, len(re.findall(r"\b(right|left|center|centre|middle|slow|fast|hov|carpool)\b", low)), 1)
                lanes += n
            # shoulder-only phrases add no lane
    return min(lanes, 4) / 4, closed


def main() -> None:
    import spacy

    register_spacy_component()
    tb = pd.read_parquet(INC / "incident_time_bins.parquet", columns=["ID", "split"])
    inc = pd.read_parquet(INC / "incidents_bay_2017.parquet", columns=["ID", "Description", "Severity"])
    inc = tb.merge(inc, on="ID", how="left")
    nlp = spacy.load(MODEL)
    nlp.add_pipe("traffic_rules", before="ner")
    rows = []
    for r, doc in zip(inc.itertuples(), nlp.pipe(inc["Description"].fillna("").astype(str))):
        ents = {}
        for e in doc.ents:
            ents.setdefault(e.label_, []).append(e.text)
        incs = ents.get("INCIDENT", [])
        lanes, closed = lanes_from(ents.get("LANES", []))
        dur = None
        for d in ents.get("DURATION", []):
            m = re.search(r"(\d+)\s*(min|hour|hr)", d, re.I)
            if m:
                dur = int(m.group(1)) * (60 if m.group(2).lower().startswith("h") else 1)
        rows.append({"ID": r.ID, "split": r.split, "Severity": int(r.Severity), "Description": r.Description,
                     "type_accident": int(any(COLLISION.search(x) for x in incs)),
                     "type_other": int(any(OTHER.search(x) and not COLLISION.search(x) for x in incs)),
                     "lanes_blocked": lanes, "road_closed": closed, "duration_min": dur,
                     "ent_INCIDENT": " | ".join(incs), "ent_LANES": " | ".join(ents.get("LANES", [])),
                     "ent_ROAD": " | ".join(ents.get("ROAD", [])), "ent_LOC": " | ".join(ents.get("LOC", [])),
                     "no_description": int(not str(r.Description or "").strip())})
    out = pd.DataFrame(rows)
    out.to_parquet(INC / "incident_nlp_ner.parquet", index=False)
    print(f"{len(out)} incidents; empty descriptions {out.no_description.sum()}")
    print("type_accident share", round(out.type_accident.mean(), 3), "| type_other share", round(out.type_other.mean(), 3))
    print("lanes_blocked>0 share", round((out.lanes_blocked > 0).mean(), 3), "| road_closed share", round(out.road_closed.mean(), 3),
          "| with duration", int(out.duration_min.notna().sum()))
    print(out.sample(8, random_state=1)[["Description", "ent_INCIDENT", "ent_LANES", "lanes_blocked", "road_closed"]].to_string(max_colwidth=70))


if __name__ == "__main__":
    main()
