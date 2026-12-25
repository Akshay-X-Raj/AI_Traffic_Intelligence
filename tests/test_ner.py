"""NER stage: rule pre-fill, span checks, scoring, gold selection and the spaCy rule component (no torch)."""
import src.nlp  # noqa: F401  (blocks torch for this process before spaCy is imported)
from src.nlp.ner_common import ANN_DIR, check_spans, entity_scores, is_gold, read_jsonl, template_group
from src.nlp.ner_rules import register_spacy_component, rule_spans


def test_rules_on_known_examples():
    t = "Accident on US-101 Eastbound at Exits 1B 1C 1st St."
    assert [(t[s:e], l) for s, e, l in rule_spans(t)] == [("Accident", "INCIDENT"), ("US-101", "ROAD"), ("Exits 1B 1C 1st St", "LOC")]
    t = "Slow traffic on CA-60 E - Pomona Fwy E from Mountain Ave (CA-60) to CA-83/Euclid Ave (CA-60) due to accident."
    got = [(t[s:e], l) for s, e, l in rule_spans(t)]
    assert ("Pomona Fwy", "ROAD") in got and ("Mountain Ave", "LOC") in got and got.count(("CA-60", "ROAD")) == 3
    t = "Entry ramp to I-210 Westbound from Sierra Madre Villa Ave Eastbound lane blocked due to accident."
    assert ("Sierra Madre Villa Ave", "LOC") in [(t[s:e], l) for s, e, l in rule_spans(t)]


def test_rule_spans_are_valid_on_whole_pool():
    rows = read_jsonl(ANN_DIR / "ner_to_annotate.jsonl")
    bad = [r["id"] for r in rows if check_spans(r["text"], rule_spans(r["text"]))]
    assert not bad, bad[:5]


def test_check_spans_catches_problems():
    t = "Accident on I-5."
    assert check_spans(t, [[0, 8, "INCIDENT"], [12, 15, "ROAD"]]) == []
    assert check_spans(t, [[12, 16, "ROAD"]])               # trailing full stop
    assert check_spans(t, [[0, 8, "INCIDENT"], [5, 10, "LOC"]])  # overlap
    assert check_spans(t, [[0, 8, "CRASH"]])                  # unknown label


def test_entity_scores_exact_match():
    gold = [[[0, 8, "INCIDENT"], [12, 15, "ROAD"]]]
    pred = [[[0, 8, "INCIDENT"], [12, 15, "LOC"]]]
    sc = entity_scores(gold, pred)
    assert sc["ALL"]["precision"] == 0.5 and sc["ALL"]["recall"] == 0.5
    assert sc["INCIDENT"]["f1"] == 1.0 and sc["ROAD"]["recall"] == 0.0


def test_only_reviewed_named_records_are_gold():
    assert is_gold({"annotation": {"annotator": "A", "reviewed": True}})
    assert not is_gold({"annotation": {"annotator": "A", "reviewed": False}})
    assert not is_gold({"annotation": {"annotator": " ", "reviewed": True}})
    assert not is_gold({"label": [[0, 1, "ROAD"]]})  # rule suggestions alone are never gold


def test_template_group_ignores_names_and_numbers():
    assert template_group("Accident on I-5 at Exit 4.") == template_group("Accident on US-101 at Main St.")


def test_spacy_rule_component():
    import spacy

    register_spacy_component()
    nlp = spacy.blank("en")
    nlp.add_pipe("traffic_rules")
    doc = nlp("Two lanes blocked due to accident on I-80 at Exit 4A Treasure Is.")
    assert [(e.text, e.label_) for e in doc.ents][:3] == [("Two lanes blocked", "LANES"), ("accident", "INCIDENT"), ("I-80", "ROAD")]


def test_lanes_from_edge_cases():
    from src.nlp.incident_nlp_features import lanes_from
    assert lanes_from(["lane 3 blocked"]) == (0.25, 0)
    assert lanes_from(["lane 1 and lane 2 blocked"]) == (0.5, 0)
    assert lanes_from(["lanes 1 and 2 blocked"]) == (0.5, 0)
    assert lanes_from(["lanes 1, 2, and 3 blocked"]) == (0.75, 0)
    assert lanes_from(["lanes #1, #2, and #3 blocked"]) == (0.75, 0)
    assert lanes_from(["lanes 1, 2 and 3 blocked"]) == (0.75, 0)
    assert lanes_from(["#1&amp;#2 lane blocked"]) == (0.5, 0)
    assert lanes_from(["#1 #2 &amp; #3 lane blocked"]) == (0.75, 0)
    assert lanes_from(["left and right lanes blocked"]) == (0.5, 0)
    assert lanes_from(["center and right lanes blocked"]) == (0.5, 0)
    assert lanes_from(["1st and 2nd lanes blocked"]) == (0.5, 0)
    assert lanes_from(["2 of the 3 lanes blocked"]) == (0.5, 0)
    assert lanes_from(["two of the three lanes blocked"]) == (0.5, 0)
    assert lanes_from(["left lane blocked, right lane open"]) == (0.25, 0)
    assert lanes_from(["lane 1 blocked and lane 2 open"]) == (0.25, 0)
    assert lanes_from(["off-ramp closed"]) == (0.0, 0)
    assert lanes_from(["road closed"]) == (0.0, 1)
    assert lanes_from(["all lanes closed"]) == (1.0, 1)
