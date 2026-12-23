"""Preprocess METR-LA (traffic-only benchmark; no incident data is ever attached to it).

Usage: python scripts/preprocess_metr_la.py      -> datasets/processed/metr_la/  (see traffic_common.py)
"""
from common import get_logger
from traffic_common import prepare

if __name__ == "__main__":
    prepare("metr_la", h5="metr-la.h5", loc="graph_sensor_locations.csv", adj="adj_mx.pkl",
            dist="distances_la_2012.csv", log=get_logger("preprocess_metr_la"))
