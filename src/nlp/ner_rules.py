"""Rule-based NER for US Accidents descriptions (blueprint 10.6: EntityRuler-style patterns).

Two uses:
1. PRE-FILL ("silver") suggestions shown in the annotation tool. They are NOT gold: every gold record is checked and
   corrected by a person (annotation.reviewed = true).
2. The "rules only" baseline row of the NER evaluation, and the rule component of the hybrid pipeline
   (registered as the spaCy component "traffic_rules").

Labelling convention (see docs/annotation/NER_ANNOTATION_GUIDELINE.md): ROAD = the road the incident is ON;
LOC = exits, cross streets, ramps' other ends and places that LOCATE it (after at / near / from / to / between ...).
Direction words (Eastbound, N, S ...) are never part of a span.
"""
from __future__ import annotations

import re

# --- building blocks -----------------------------------------------------------------------------------------------
_ROUTE = r"(?:(?:I|US|CA|SR|CR|Hwy|County\s+Hwy|County\s+Rd|State\s+Highway|State\s+Route|Interstate|Highway|Route)[-\s]?[A-Z]?\d{1,4}[A-Z]?(?:\s(?:Bus|Business))?)"
_SUFFIX = (r"(?:St|Ave|Av|Blvd|Rd|Dr|Pkwy|Expy|Expressway|Hwy|Fwy|Freeway|Way|Ln|Pl|Ct|Cir|Circle|Plz|Plaza|Ter|Trl|Loop|"
           r"Sq|Pike|Tpke|Real|Row|Mall|Walk|Path|Crossing|Xing|Tunnel|Bridge|Byp|Bypass|Road|Street|Avenue|Drive|"
           r"Boulevard|Lane|Court|Parkway|Highway)")
_WORD = r"(?:\b(?!(?:At|On|From|To|Between|Near|And|The|Accident)\b)[A-Z0-9][A-Za-z0-9'\.&]*)"
# a named road: 1-5 capitalised/numeric words then a street suffix ("Sierra Madre Villa Ave", "E 4th St"), but not the
# "Drive with caution" boiler-plate; or a suffix-first numbered road ("Road 56", "Avenue 400")
_SUFFIX_ANYCASE = rf"(?:{_SUFFIX}|{_SUFFIX.upper()})"  # Title-case or ALL-CAPS only, so lowercase "lane", "drive" never match
_PART = r"(?:la|de|del|el|los|las|di|du|von|van|y)"  # lowercase name particles: "W la Palma Ave", "Rio del Mar Blvd"
_NAMED = (rf"(?:{_WORD}\s(?:(?:{_WORD}|{_PART})\s){{0,4}}\b{_SUFFIX_ANYCASE}\b(?!\s+with\s+caution)"
          rf"|\b(?:Road|Avenue|Street|Route|ROAD|AVENUE|STREET|ROUTE)\s(?:\d+[A-Z]?|[A-Z])\b)")
_EXIT = r"(?:\bExits?\s(?:\d+[A-Z]?\b\s?)+(?:{road})?)"
ROAD_LIKE = re.compile(rf"(?:{_EXIT.format(road=rf'(?:{_ROUTE}|{_NAMED})')}|\bexits?\s\[?\d+[A-Z]?\]?|\b{_ROUTE}\b|{_NAMED})")
_STOP = {"Accident", "Exit", "Exits", "The", "Northbound", "Southbound", "Eastbound", "Westbound", "Lane", "Lanes", "SigAlert", "Slow"}
PLACE = re.compile(r"\b(?:from|to|at|near|in|between|past)\s+((?:[A-Z][a-z]+)(?:\s[A-Z][a-z]+){0,2})\b")
_ALIAS_GAP = re.compile(r"^\s*(?:(?:N|S|E|W|Northbound|Southbound|Eastbound|Westbound)\s*)?(?:-|/)\s*$")
_ROUTE_RE = re.compile(rf"^{_ROUTE}$")
RADIO_LOC = re.compile(r"\b(?:JSO|JNO|JEO|JWO|EO|WO)\s+((?:THE\s+)?[A-Z0-9][A-Z0-9\-]*(?:\s(?!\d+\s*FEET)[A-Z][A-Z0-9\-]*)?)")

_ON = re.compile(r"\b(?:on|onto|ramp\s+to|ramp\s+from)\s+(?:the\s+)?(?:entry\s+ramp\s+to\s+|exit\s+ramp\s+from\s+)?$", re.I)
_LOC_CUE = re.compile(r"\b(?:at|near|from|to|between|and|before|after|past|beyond|of|by|JSO|JNO|JEO|JWO|AT)\s+(?:the\s+)?$", re.I)
_DIRECTIONS = re.compile(r"^(?:Northbound|Southbound|Eastbound|Westbound|N|S|E|W|NB|SB|EB|WB)$")

INCIDENT = re.compile(r"\b(?:multi-vehicle\s+(?:accident|crash|collision)|accident|crash|collision|obstruction|fuel\s+spill(?:age)?|emergency\s+repairs|"
                      r"incident|stalled\s+(?:vehicle|truck|car)|disabled\s+(?:vehicle|truck|car|bus)|(?:vehicle|car|truck|brush)\s+fire|"
                      r"overturned\s+(?:vehicle|truck|car)|jackknifed\s+(?:truck|tractor\s+trailer|big\s+rig)|spun\s+out\s+vehicle|"
                      r"debris|recovery\s+work|police\s+activity|construction)\b", re.I)
LANES = re.compile(r"(?:(?:#\d+(?:/#\d+)*|right(?:\s+hand)?|left(?:\s+hand)?|center|centre|middle|slow|fast|hov|carpool|express|"
                   r"cd|turn|shoulder|hard|median|first|second|third|fourth|fifth|one|two|three|four|five|all|\d+(?:st|nd|rd|th)?)(?:\s*(?:&amp;|&|,|/|and)\s*|\s+))*"
                   r"(?:lanes?|shoulders?)\s+(?:(?:is|are|have\s+been|has\s+been)\s+)?(?:blocked|closed|reduced|re-?opened|open)\b"
                   r"|\b(?:road|ramp|street|highway|freeway|bridge|exit)\s+(?:is\s+)?closed\b|\broad\s+closure\b", re.I)
SEVERITY = re.compile(r"\b(?:slow\s+traffic|stationary\s+traffic|queueing\s+traffic|heavy\s+traffic|expect\s+(?:long\s+)?delays|delays\s+expected|"
                      r"serious|minor|fatal(?:ity|ities)?|major|severe|injur(?:y|ies|ed))\b", re.I)
DURATION = re.compile(r"\b(?:for\s+(?:about\s+|approximately\s+|up\s+to\s+)?)?\d+\s*(?:-\s*\d+\s*)?(?:mins?|minutes|hrs?|hours?)\b", re.I)
RADIO_ROUTE = re.compile(r"(?:\b(?:NB|SB|EB|WB)\s+((?:SR|I|US)?\d{1,3})|\b((?:SR|I|US)\d{1,3}))\b")
CLOSED = re.compile(r"\bclosed\b(?!\s+their)", re.I)  # "FSP has closed their incident" = job finished, not a closure


def _trim(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and (text[s].isspace() or text[s] in "(,;:"):
        s += 1
    while e > s and (text[e - 1].isspace() or text[e - 1] in ".,;:)"):
        e -= 1
    # drop a trailing direction word ("Fwy S", "I-5 Southbound")
    parts = text[s:e].rsplit(" ", 1)
    if len(parts) == 2 and _DIRECTIONS.match(parts[1]):
        e = s + len(parts[0])
    return s, e


def rule_spans(text: str) -> list[list]:
    """Non-overlapping [start, end, label] suggestions, sorted. Longer / earlier-priority matches win."""
    cands: list[tuple[int, int, str, int]] = []  # (start, end, label, priority)
    for m in INCIDENT.finditer(text):
        cands.append((m.start(), m.end(), "INCIDENT", 2))
    for m in LANES.finditer(text):
        cands.append((m.start(), m.end(), "LANES", 1))
    for m in SEVERITY.finditer(text):
        lab = "SEVERITY"
        cands.append((m.start(), m.end(), lab, 3))
    for m in DURATION.finditer(text):
        cands.append((m.start(), m.end(), "DURATION", 1))
    for m in ([] if sum(c.islower() for c in text) < 3 else CLOSED.finditer(text)):  # "Entry ramp to CA-14 ... closed", "CA-120 is closed" (inside a lane phrase, LANES wins)
        cands.append((m.start(), m.end(), "LANES", 2))
    radio = sum(c.islower() for c in text) < 3  # all-caps CHP radio log: only the two radio patterns are reliable
    first_route = True
    for m in RADIO_ROUTE.finditer(text):
        g = 1 if m.group(1) else 2
        to_cue = re.search(r"\b(?:TO|TRANS(?:\s+TO)?)\s+(?:NB|SB|EB|WB)?\s*$", text[:m.start(g)])
        loc_cue = re.search(r"\b(?:JSO|JNO|JEO|JWO|EO|WO)\s+$", text[:m.start(g)])  # "JSO SR166" locates
        lab = "LOC" if (to_cue or loc_cue) else "ROAD"
        cands.append((m.start(g), m.end(g), lab, 4))
        first_route = False
    for m in re.finditer(r"\bHOUSE\s+\d+", text):  # "near HOUSE 1299"
        cands.append((m.start(), m.end(), "LOC", 4))
    for m in RADIO_LOC.finditer(text):
        cands.append((m.start(1), m.end(1), "LOC", 4))
    prev = None  # (end, label) of the previous road-like chunk, for aliases "San Diego Fwy S - I-5 S", "CR-J31/Road 56"
    for m in ([] if radio else ROAD_LIKE.finditer(text)):
        s, e = _trim(text, m.start(), m.end())
        if e - s < 2:
            continue
        before = text[max(0, s - 40):s]
        # bracketed road after a cross point: ROAD if it repeats the incident road (same text as an earlier ROAD, or the same
        # bracket appears more than once: "from A (X) to B (X)"), otherwise an alternative name of the cross street -> LOC
        inside_parens = text[max(0, s - 1):s] == "(" and (
            text.count("(" + text[s:e]) > 1 or any(lab_ == "ROAD" and text[s_:e_] == text[s:e] for s_, e_, lab_, _ in cands))
        gap = text[prev[0]:s] if prev else None
        is_exit = text[s:e].lower().startswith("exit")
        if is_exit:
            lab = "LOC"  # exits always locate
        elif prev and (_ALIAS_GAP.match(gap) or (gap == " " and prev[2])):  # "CA-58 Bakersfield Tehachapi Hwy" = same road
            lab = prev[1]
        elif inside_parens or (_ON.search(before) and text[max(0, s - 1):s] != "("):
            lab = "ROAD"
        else:
            lab = "LOC"  # at / near / from / to / between ..., exits, and sentence-initial "Ramp to 4th St" (annotator checks)
        cands.append((s, e, lab, 5))
        prev = (e, lab, bool(_ROUTE_RE.match(text[s:e])))
    for m in ([] if radio else PLACE.finditer(text)):  # bare place names after a cue: "from Fallbrook", "in Los Gatos"
        if m.group(1).split()[0] not in _STOP:
            cands.append((m.start(1), m.end(1), "LOC", 6))
    # resolve overlaps: prefer lower priority number, then longer span
    cands.sort(key=lambda c: (c[3], -(c[1] - c[0]), c[0]))
    chosen: list[tuple[int, int, str]] = []
    for s, e, lab, _ in cands:
        s, e = _trim(text, s, e) if lab in ("ROAD", "LOC") else (s, e)
        if lab in ("ROAD", "LOC"):  # a road running into a lane phrase ("AVIATION BLVD Road closed"): cut it short
            for cs, ce, _ in chosen:
                if s < cs < e:
                    s, e = _trim(text, s, cs)
        if e <= s or any(not (e <= cs or s >= ce) for cs, ce, _ in chosen):
            continue
        chosen.append((s, e, lab))
    return [[s, e, lab] for s, e, lab in sorted(chosen)]


def register_spacy_component():
    """Register "traffic_rules": sets doc.ents from rule_spans (contract alignment). Placed before "ner" in the hybrid
    pipeline; spaCy's NER keeps entities that are already set and predicts around them."""
    from spacy.language import Language
    from spacy.util import filter_spans

    if "traffic_rules" in Language.factories:
        return

    @Language.component("traffic_rules")
    def traffic_rules(doc):
        spans = [doc.char_span(s, e, label=lab, alignment_mode="contract") for s, e, lab in rule_spans(doc.text)]
        doc.ents = filter_spans([sp for sp in spans if sp is not None])
        return doc
