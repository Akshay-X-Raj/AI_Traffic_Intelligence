"""SYNTHETIC training sentences for the intent classifier of the query interface (E8, blueprint 10.8: "TF-IDF +
logistic regression trained on 150-300 templated and paraphrased utterances"). Generated from templates filled with
gazetteer names; written by the developer, NOT by the team member who writes the held-out test queries, and never
used for evaluation. Deterministic (seed 0).
    python -m src.nlp.nlq_templates      -> datasets/annotations/nlq/train_templated.jsonl
"""
from __future__ import annotations

import json
import random

from src import ROOT

T = {
    "route_query": ["route from {a} to {b}", "how do i get from {a} to {b}", "fastest way from {a} to {b}", "take me to {b} from {a}",
                    "directions to {b}", "best route to {b} avoiding traffic", "drive from {a} to {b} at {t}", "i need to go to {b}",
                    "shortest route between {a} and {b}", "get me to {b} without accidents", "navigate to {b}",
                    "which way should i take to {b}", "{a} to {b} please", "plan a trip from {a} to {b}", "quickest path to {b}",
                    "show me a route to {b} leaving at {t}", "how should i drive to {b} from {a}", "best road to {b} skipping freeways"],
    "eta_query": ["how long from {a} to {b}", "how long will it take to get to {b}", "eta to {b}", "travel time from {a} to {b}",
                  "when will i reach {b} if i leave at {t}", "how many minutes to {b}", "how much time from {a} to {b}",
                  "estimated arrival at {b}", "how long is the drive to {b} right now", "time to reach {b} from {a}",
                  "if i leave {a} at {t} when do i get to {b}", "duration of the trip to {b}"],
    "traffic_status": ["how is traffic on {f}", "is {f} congested", "traffic near {a}", "how busy is {a} right now",
                       "any jams on {f}", "what are speeds like on {f}", "is it slow around {a}", "traffic conditions in {a}",
                       "how's the traffic", "is {f} moving", "current speed on {f}", "is there congestion near {a} at {t}",
                       "is {f} backed up", "show me traffic around {a}"],
    "incident_query": ["any accidents near {a}", "are there incidents on {f}", "crashes on {f} right now", "what happened on {f}",
                       "is there a crash near {a}", "accidents around {a} at {t}", "any road closures near {a}",
                       "incidents in {a}", "show collisions on {f}", "was there an accident on {f}", "any wrecks near {a}"],
    "fallback": ["hello", "what can you do", "thanks", "who made you", "tell me a joke", "what's the weather", "help",
                 "good morning", "what is stgcn", "can you book a cab", "play some music", "how are you"],
}


def generate(n_per_template: int = 3, seed: int = 0) -> list[dict]:
    from src.nlp.nl_query import gazetteer
    rng = random.Random(seed)
    g = gazetteer()
    places = [x["name"] for x in g if x["kind"] in ("city", "landmark", "interchange")]
    fwys = [x["name"] for x in g if x["kind"] == "freeway"]
    times = ["8 am", "5:30 pm", "17:45", "9", "noon"]
    out = []
    for intent, temps in T.items():
        for tpl in temps:
            for _ in range(n_per_template if "{" in tpl else 1):
                a, b = rng.sample(places, 2)
                out.append({"text": tpl.format(a=a, b=b, f=rng.choice(fwys), t=rng.choice(times)), "intent": intent, "synthetic": True})
    return out


def main() -> None:
    d = generate()
    p = ROOT / "datasets" / "annotations" / "nlq" / "train_templated.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(x) for x in d) + "\n", encoding="utf-8")
    print(len(d), "synthetic training sentences ->", p)


if __name__ == "__main__":
    main()
