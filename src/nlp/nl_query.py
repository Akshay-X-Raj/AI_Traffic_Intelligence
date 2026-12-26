"""Natural-language query interface (E8, blueprint 10.8 and 16.9): free text -> intent and slots -> validated request.

Intents: route_query, eta_query, traffic_status, incident_query, fallback.
Slots:   origin, destination, location (the place a traffic or incident question is about; added to the blueprint's
         five so those questions have somewhere to put it), depart_time ("now", "+20m" or "HH:MM"), preference
         (fastest | shortest), avoid (subset of congestion, incidents, highways).

Intent = trigger-phrase rules in priority order; when no rule fires, a TF-IDF + logistic-regression classifier
trained on generated template sentences (nlq_templates.py, synthetic) decides if it is confident (p >= 0.6), else
fallback. Slots = regular expressions (the blueprint's spaCy Matcher patterns written as regex, because spaCy is
blocked on the development laptop by Windows Application Control). Places are resolved against the offline gazetteer
(nlq_gazetteer.py). No torch, no network.
"""
from __future__ import annotations

import difflib
import json
import re
from functools import lru_cache

from src import PROC

GAZ = PROC / "graph" / "gazetteer.json"
INTENTS = ["route_query", "eta_query", "traffic_status", "incident_query", "fallback"]
SLOTS = ["origin", "destination", "location", "depart_time", "preference", "avoid"]

STOP = (r"(?=\s+(?:to|from|and|avoiding|avoid|without|via|at|by|leaving|departing|depart|around|after|in\s+\d|now|right\s+now|"
        r"please|using|taking|with|on\s+(?:the\s+)?(?:fastest|shortest)|fastest|shortest|quickest|tomorrow|today|tonight|this|"
        r"if|for|but|then|or)\b|\s*[?.!,;]|\s*$)")
PLACE = r"(?P<{n}>[a-z0-9][a-z0-9 .'/&-]*?)"

R_ETA = re.compile(r"\b(how long|how much time|eta|travel time|when (?:will|would|do|can) i (?:arrive|reach|get)|time to (?:get|reach|drive)|minutes? (?:to|from))\b")
R_ROUTE = re.compile(r"\b(route|routes|directions?|how (?:do|can|should) i get|get me|take me|way to|best way|drive|driving|go to|get to|"
                     r"navigate|head(?:ing)? to|travel(?:ling)? (?:to|from)|from .+ to .+|between .+ and .+)\b")
R_INC = re.compile(r"\b(accidents?|crash(?:es)?|incidents?|collisions?|closures?|closed|pile-?up|wreck|anything happen|what happened)\b")
R_TRAFFIC = re.compile(r"\b(traffic|congest\w*|jam(?:med|s)?|busy|slow|speeds?|how is|how's|hows|conditions?|backed up|moving|clear)\b")
R_AVOID = re.compile(r"\b(?:avoid(?:ing|s)?|without|no|stay(?:ing)? off|skip(?:ping)?|not on|away from|steer clear of|bypass(?:ing)?)\s+((?:\w+[\s,]*){1,6})")
LEX = {"congestion": r"traffic|jams?|congest\w*|slow|busy|rush",
       "incidents": r"accidents?|crash(?:es)?|incidents?|collisions?|wrecks?|closures?",
       "highways": r"freeways?|highways?|motorways?|interstates?"}
R_TIME = re.compile(r"\b(?:at|around|after|by|leaving|departing|depart|leave|start(?:ing)?)?\s*(?:at\s+)?"
                    r"(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.|o'?clock)?\b")
R_IN = re.compile(r"\bin\s+(\d{1,3})\s*(min(?:ute)?s?|hours?|hrs?|h)\b")
R_NOW = re.compile(r"\b(now|right now|immediately|asap)\b")


def norm(text: str) -> str:
    t = text.lower().replace("’", "'")
    t = re.sub(r"\s+", " ", t).strip()
    return t


# ------------------------------------------------------------------------------------------------ gazetteer
@lru_cache(maxsize=1)
def gazetteer() -> list[dict]:
    return json.loads(GAZ.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _alias_index() -> dict:
    idx = {}
    for g in gazetteer():
        for a in g["aliases"]:
            idx.setdefault(a, g)
    return idx


def resolve_place(span: str | None) -> dict | None:
    """Exact alias, else the longest alias inside the span (word-bounded), else a close spelling (difflib >= 0.85)."""
    if not span:
        return None
    s = re.sub(r"^(?:the|downtown|central|north|south|east|west)\s+", "", span.strip(" .,'"))
    s = re.sub(r"\s+(?:area|city|downtown|exit|interchange)$", "", s) or s
    idx = _alias_index()
    if span in idx:
        return idx[span]
    if s in idx:
        return idx[s]
    best = None
    for a, g in idx.items():
        if len(a) >= 3 and re.search(rf"(?<![\w-]){re.escape(a)}(?![\w-])", span) and (best is None or len(a) > len(best[0])):
            best = (a, g)
    if best:
        return best[1]
    m = difflib.get_close_matches(s, list(idx), n=1, cutoff=0.85)
    return idx[m[0]] if m else None


# ------------------------------------------------------------------------------------------------ intent
def rule_intent(t: str) -> str | None:
    if R_ETA.search(t):
        return "eta_query"
    if R_ROUTE.search(t):
        return "route_query"
    if R_INC.search(t):
        return "incident_query"
    if R_TRAFFIC.search(t):
        return "traffic_status"
    return None


@lru_cache(maxsize=1)
def _classifier():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    from src.nlp.nlq_templates import generate
    data = generate()
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
                        LogisticRegression(max_iter=2000, C=4.0))
    clf.fit([norm(d["text"]) for d in data], [d["intent"] for d in data])
    return clf


def classify_intent(text: str, use_classifier: bool = True) -> tuple[str, float]:
    t = norm(text)
    r = rule_intent(t)
    if r:
        return r, 1.0
    if use_classifier:
        try:
            clf = _classifier()
        except ImportError:
            return "fallback", 0.0
        p = clf.predict_proba([t])[0]
        k = int(p.argmax())
        if p[k] >= 0.6:
            return clf.classes_[k], float(p[k])
    return "fallback", 0.0


# ------------------------------------------------------------------------------------------------ slots
def _grab(pattern: str, t: str, *names):
    m = re.search(pattern, t)
    return tuple(m.group(n).strip() if m and m.group(n) else None for n in names) if m else (None,) * len(names)


def extract_places(t: str, intent: str) -> dict:
    o = d = loc = None
    P = lambda n: PLACE.format(n=n)
    for pat, names in ((rf"\bfrom\s+{P('o')}{STOP}.*?\bto\s+{P('d')}{STOP}", ("o", "d")),
                       (rf"\bto\s+{P('d')}{STOP}.*?\bfrom\s+{P('o')}{STOP}", ("o", "d")),
                       (rf"\bbetween\s+{P('o')}\s+and\s+{P('d')}{STOP}", ("o", "d"))):
        o, d = _grab(pat, t, *names)
        if o and d:
            break
    if not d:
        (d,) = _grab(rf"\b(?:to|reach|get to|go to|towards?|for|heading to|drive to|way to)\s+{P('d')}{STOP}", t, "d")
        if d and not resolve_place(d) and intent not in ("route_query", "eta_query"):
            d = None
    if not o:
        (o,) = _grab(rf"\bfrom\s+{P('o')}{STOP}", t, "o")
    if not (o or d):
        o, d = _grab(rf"^(?:route\s+)?{P('o')}\s+to\s+{P('d')}{STOP}", t, "o", "d")
        if not (resolve_place(o) and resolve_place(d)):
            o = d = None
    if intent in ("traffic_status", "incident_query"):
        (loc,) = _grab(rf"\b(?:on|near|around|at|in|by|along|close to|next to|of)\s+{P('l')}{STOP}", t, "l")
        if loc and not resolve_place(loc):
            loc = None
        if not loc:                                             # "is 101 jammed", "how's san jose"
            hits = [a for a in _alias_index() if len(a) >= 3 and re.search(rf"(?<![\w-]){re.escape(a)}(?![\w-])", t)]
            loc = max(hits, key=len) if hits else None
        if not loc and (o or d):
            loc = d or o
        o = d = None
    return {"origin": o, "destination": d, "location": loc}


def extract_time(t: str) -> str | None:
    m = R_IN.search(t)
    if m:
        n = int(m.group(1)) * (60 if m.group(2).startswith("h") else 1)
        return f"+{n}m"
    if R_NOW.search(t):
        return "now"
    for m in R_TIME.finditer(t):
        h, mi, ap = int(m.group(1)), m.group(2), (m.group(3) or "").replace(".", "")
        cue = m.group(0).strip().split()[0] in ("at", "around", "after", "by", "leaving", "departing", "depart", "leave", "starting", "start")
        if not (mi or ap or cue):
            continue                                            # a bare number is a road ("101"), not a time
        if h > 23 or (mi and int(mi) > 59) or (ap and h > 12) or (not mi and not ap and h > 12) or (cue and not mi and not ap and h in (17, 85, 87)):
            continue
        if ap.startswith("p") and h < 12:
            h += 12
        if ap.startswith("a") and h == 12:
            h = 0
        return f"{h:02d}:{int(mi or 0):02d}"
    return None


def extract_slots(text: str, intent: str | None = None) -> dict:
    t = norm(text)
    intent = intent or classify_intent(text)[0]
    pl = extract_places(t, intent)
    avoid = set()
    for m in R_AVOID.finditer(t):
        for k, pat in LEX.items():
            if re.search(rf"\b(?:{pat})\b", m.group(1)):
                avoid.add(k)
    pref = "shortest" if re.search(r"\b(shortest|least distance|fewest miles|shorter)\b", t) else \
        "fastest" if re.search(r"\b(fastest|quickest|fast|quick|quicker|fastest way)\b", t) else None
    # a place span may have swallowed a trailing avoid phrase: trim at the lexicon
    for k in ("origin", "destination", "location"):
        if pl[k]:
            pl[k] = re.split(r"\s+(?:avoid\w*|without|no)\s", pl[k])[0].strip()
    return {**pl, "depart_time": extract_time(t), "preference": pref, "avoid": sorted(avoid)}


def parse(text: str, use_classifier: bool = True) -> dict:
    intent, conf = classify_intent(text, use_classifier)
    return {"intent": intent, "confidence": round(conf, 3), **extract_slots(text, intent)}


# ------------------------------------------------------------------------------------------------ validation
def validate_frame(frame: dict, have_default_origin: bool = False) -> dict:
    """Resolve places; for a route: both ends known, not freeways only, not identical. Returns frame + valid/message."""
    f = dict(frame)
    res = {k: resolve_place(f.get(k)) for k in ("origin", "destination", "location")}
    for k, g in res.items():
        f[f"{k}_resolved"] = g["name"] if g else None
    msg, ok = None, True
    it = f["intent"]
    if it == "fallback":
        ok, msg = False, ("I can answer route, travel-time, traffic and incident questions for the San Jose freeway "
                          "network, e.g. “fastest route from Cupertino to Milpitas avoiding accidents”.")
    elif it in ("route_query", "eta_query"):
        for k in ("origin", "destination"):
            if f.get(k) and not res[k]:
                ok, msg = False, f"I don't know “{f[k]}”. Try a city, an exit street or an interchange in the San Jose area."
                break
        if ok and not f.get("destination"):
            ok, msg = False, "Where do you want to go?"
        elif ok and not f.get("origin") and not have_default_origin:
            ok, msg = False, "Where are you starting from?"
        elif ok and any(res[k] and res[k]["kind"] == "freeway" for k in ("origin", "destination")):
            ok, msg = False, "A whole freeway is not a start or end point: name an exit street, a city or an interchange."
        elif ok and res["origin"] and res["destination"] and res["origin"]["name"] == res["destination"]["name"]:
            ok, msg = False, "The start and the destination are the same place."
    else:
        if f.get("location") and not res["location"]:
            ok, msg = False, f"I don't know “{f['location']}”. Try a freeway, a city or an exit street in the San Jose area."
        elif not f.get("location"):
            f["location_resolved"] = None                      # whole network
    f["valid"], f["message"] = ok, msg
    f["_places"] = res
    return f
