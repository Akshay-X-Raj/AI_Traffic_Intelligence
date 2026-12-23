"""Study-area gazetteer for the natural-language query interface (E8, blueprint 10.8), built OFFLINE from local data only
(no geocoding service is called):

  city          the 12 cities of the 2017 PeMS-BAY incident records (US Accidents `City`); point = median incident
                location in that city (these lie on the freeways, which is where routes start and end)
  landmark      cross streets and exits named in the incident descriptions (LOC entities of the team-annotated NER
                output, "Exit 4 Meridian Ave" -> "Meridian Ave"), at least 3 incidents; point = median incident location
  interchange   OSM nodes where two numbered freeways meet ("US 101 / I-280"); point = mean of those nodes
  freeway       the freeway route numbers of the routing graph (no point: used by traffic questions, and a route end
                that is only a freeway gets a clarification question)

Each entry: name, kind, aliases (lower case, as matched), lat, lon, n (records behind it), source. Places further than
2 km from the freeway routing graph are dropped. Output: datasets/processed/graph/gazetteer.json
    python -m src.nlp.nlq_gazetteer
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from src import PROC

INC = PROC / "incidents_bay_2017"
OUT = PROC / "graph" / "gazetteer.json"
SUFFIX = {"rd": "road", "ave": "avenue", "blvd": "boulevard", "expy": "expressway", "pkwy": "parkway", "pky": "parkway",
          "st": "street", "dr": "drive", "ln": "lane", "way": "way", "fwy": "freeway"}
FREEWAYS = {"US101": ("US 101", ["us 101", "us-101", "101", "highway 101", "hwy 101", "route 101", "the 101", "bayshore freeway"]),
            "I280": ("I-280", ["i-280", "i 280", "280", "interstate 280", "highway 280", "hwy 280", "the 280", "junipero serra freeway"]),
            "I880": ("I-880", ["i-880", "i 880", "880", "interstate 880", "highway 880", "hwy 880", "the 880", "nimitz freeway"]),
            "I680": ("I-680", ["i-680", "i 680", "680", "interstate 680", "highway 680", "hwy 680", "the 680"]),
            "SR85": ("CA-85", ["ca-85", "ca 85", "sr 85", "sr-85", "85", "highway 85", "hwy 85", "route 85", "the 85", "west valley freeway"]),
            "SR87": ("CA-87", ["ca-87", "ca 87", "sr 87", "sr-87", "87", "highway 87", "hwy 87", "route 87", "the 87", "guadalupe parkway", "guadalupe pkwy"]),
            "SR17": ("CA-17", ["ca-17", "ca 17", "sr 17", "sr-17", "17", "highway 17", "hwy 17", "route 17", "the 17"]),
            "SR237": ("CA-237", ["ca-237", "ca 237", "sr 237", "sr-237", "237", "highway 237", "hwy 237", "route 237", "the 237"])}


def _aliases(name: str) -> list[str]:
    low = name.lower()
    out = {low}
    words = low.split()
    if words and words[-1].rstrip(".") in SUFFIX:
        out.add(" ".join(words[:-1] + [SUFFIX[words[-1].rstrip(".")]]))
        if len(words) > 1:
            out.add(" ".join(words[:-1]))            # "meridian ave" -> "meridian"
    return sorted(out)


def build() -> list[dict]:
    from src.routing.graph import load_graph
    _, e, n = load_graph()
    gnodes = sorted(set(e.u) | set(e.v))
    gxy = n.loc[gnodes, ["lat", "lon"]].to_numpy()

    def near_graph(lat, lon, km=2.0):
        d = np.hypot((gxy[:, 0] - lat) * 111.0, (gxy[:, 1] - lon) * 111.0 * np.cos(np.radians(lat)))
        return d.min() <= km

    raw = pd.read_parquet(INC / "incidents_bay_2017.parquet", columns=["ID", "City", "Start_Lat", "Start_Lng"])
    raw = raw.dropna(subset=["Start_Lat"]).astype({"Start_Lat": float, "Start_Lng": float})
    out = []
    for city, g in raw.groupby("City"):
        if len(g) >= 5 and near_graph(g.Start_Lat.median(), g.Start_Lng.median()):
            out.append({"name": city, "kind": "city", "aliases": [city.lower()], "lat": round(g.Start_Lat.median(), 6),
                        "lon": round(g.Start_Lng.median(), 6), "n": int(len(g)), "source": "US Accidents City (median incident location)"})
    ner = pd.read_parquet(INC / "incident_nlp_ner.parquet", columns=["ID", "ent_LOC"]).merge(raw, on="ID")
    rows = []
    for r in ner.itertuples():
        for part in str(r.ent_LOC or "").split("|"):
            p = re.sub(r"^\s*Exits?\s+(?:[0-9]+[A-Z]?\s+)+", "", part.strip())
            p = re.sub(r"\s+", " ", p).strip(" ,.")
            if re.search(r"\b(Rd|Ave|Blvd|Expy|Pkwy|Pky|St|Dr|Ln|Way)\.?$", p) and not re.match(r"^(I|US|CA|SR)[- ]?\d", p):
                rows.append((p, r.Start_Lat, r.Start_Lng))
    lm = pd.DataFrame(rows, columns=["name", "lat", "lon"])
    taken = {a for x in out for a in x["aliases"]} | {a for _, al in FREEWAYS.values() for a in al}
    lm = lm[lm.name.str.split().str.len() >= 2]                      # "St" alone is not a place
    for name, g in lm.groupby("name"):
        if len(g) >= 3 and near_graph(g.lat.median(), g.lon.median()):
            al = [a for a in _aliases(name) if a not in taken]
            if al:
                out.append({"name": name, "kind": "landmark", "aliases": al, "lat": round(g.lat.median(), 6),
                            "lon": round(g.lon.median(), 6), "n": int(len(g)), "source": "incident descriptions (NER LOC, median incident location)"})
                taken.update(al)
    # interchanges: graph nodes touched by edges of two different numbered freeways
    keyed = e[e.route_keys != ""]
    touch = {}
    for r in keyed.itertuples():
        for k in r.route_keys.split(";"):
            for nd in (r.u, r.v):
                touch.setdefault(nd, set()).add(k)
    pairs = {}
    for nd, ks in touch.items():
        ks = sorted(k for k in ks if k in FREEWAYS)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                pairs.setdefault((ks[i], ks[j]), []).append(nd)
    for (a, b), nds in pairs.items():
        la, lo = n.loc[nds, "lat"].mean(), n.loc[nds, "lon"].mean()
        na, nb = FREEWAYS[a][0], FREEWAYS[b][0]
        sa, sb = na.split()[-1].split("-")[-1], nb.split()[-1].split("-")[-1]
        al = [f"{na} / {nb}".lower(), f"{sa}/{sb}", f"{sb}/{sa}", f"{sa} and {sb} interchange", f"{sa}/{sb} interchange", f"{sb}/{sa} interchange"]
        out.append({"name": f"{na} / {nb} interchange", "kind": "interchange", "aliases": al, "lat": round(float(la), 6),
                    "lon": round(float(lo), 6), "n": len(nds), "source": "OpenStreetMap freeway graph"})
    for k, (name, al) in FREEWAYS.items():
        if (e.route_keys.str.contains(k)).any():
            out.append({"name": name, "kind": "freeway", "aliases": al, "route_key": k, "lat": None, "lon": None,
                        "n": int(e.route_keys.str.contains(k).sum()), "source": "OpenStreetMap freeway graph"})
    return out


def main() -> None:
    g = build()
    OUT.write_text(json.dumps(g, indent=1), encoding="utf-8")
    print({k: sum(x["kind"] == k for x in g) for k in ("city", "landmark", "interchange", "freeway")}, "->", OUT)


if __name__ == "__main__":
    main()
