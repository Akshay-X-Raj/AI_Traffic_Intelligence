"""Query parser (E8): each pattern has positive and negative cases; out-of-area, identical ends and missing slots are
handled (blueprint 16.9). Developer unit tests only, not evaluation data."""
import pytest

from src.nlp.nl_query import classify_intent, extract_time, parse, validate_frame


@pytest.mark.parametrize("text,intent", [
    ("fastest route from cupertino to milpitas", "route_query"),
    ("how long from los gatos to san jose", "eta_query"),
    ("is 101 jammed", "traffic_status"),
    ("any accidents near cupertino", "incident_query"),
    ("tell me a joke", "fallback"),
])
def test_intents(text, intent):
    assert classify_intent(text)[0] == intent


def test_from_to_and_reverse_order():
    a = parse("route from Campbell to Sunnyvale")
    b = parse("route to Sunnyvale from Campbell")
    assert (a["origin"], a["destination"]) == (b["origin"], b["destination"]) == ("campbell", "sunnyvale")


def test_between_and_interchange():
    f = validate_frame(parse("shortest drive between 85/101 and zanker rd"))
    assert f["origin_resolved"] == "CA-85 / US 101 interchange" and f["destination_resolved"] == "Zanker Rd"
    assert f["preference"] == "shortest"


def test_avoid_lexicon_positive_and_negative():
    assert parse("route from campbell to milpitas avoiding accidents and traffic")["avoid"] == ["congestion", "incidents"]
    assert parse("route from campbell to milpitas without freeways")["avoid"] == ["highways"]
    assert parse("route from campbell to milpitas")["avoid"] == []


@pytest.mark.parametrize("text,t", [("at 5:30 pm", "17:30"), ("leaving at 8 am", "08:00"), ("at 17:45", "17:45"),
                                    ("in 20 minutes", "+20m"), ("in 1 hour", "+60m"), ("right now", "now"),
                                    ("on 101", None), ("from campbell to milpitas", None)])
def test_times(text, t):
    assert extract_time(text) == t


def test_bare_road_number_is_a_place_not_a_time():
    f = validate_frame(parse("is 280 slow"))
    assert f["location_resolved"] == "I-280" and f["depart_time"] is None


def test_out_of_area_and_same_place_rejected():
    f = validate_frame(parse("route from cupertino to los angeles"))
    assert not f["valid"] and "don't know" in f["message"]
    g = validate_frame(parse("route from campbell to campbell"))
    assert not g["valid"] and "same place" in g["message"]


def test_missing_slot_asks_a_question():
    f = validate_frame(parse("take me to sunnyvale"))
    assert not f["valid"] and f["message"] == "Where are you starting from?"
    assert validate_frame(parse("take me to sunnyvale"), have_default_origin=True)["valid"]
    assert validate_frame(parse("get me directions"))["message"] == "Where do you want to go?"


def test_freeway_is_not_a_route_end():
    f = validate_frame(parse("route from 101 to milpitas"))
    assert not f["valid"] and "freeway" in f["message"]


def test_classify_intent_fallback_without_sklearn(monkeypatch):
    import src.nlp.nl_query as nlq

    def _missing():
        raise ModuleNotFoundError("No module named 'sklearn'")

    monkeypatch.setattr(nlq, "_classifier", _missing)
    assert classify_intent("what is the weather on Mars?") == ("fallback", 0.0)
