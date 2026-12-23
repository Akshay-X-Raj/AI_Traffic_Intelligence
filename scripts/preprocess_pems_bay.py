"""Preprocess PeMS-BAY (primary dataset for incident and weather integration).

Same pipeline and outputs as METR-LA (traffic_common.prepare), so both datasets share one loader.
Timestamps are naive local Pacific wall-clock time: the file skips 2017-03-12 02:00-02:55 (DST start).
Usage: python scripts/preprocess_pems_bay.py      -> datasets/processed/pems_bay/
"""
from common import get_logger
from traffic_common import prepare

if __name__ == "__main__":
    prepare("pems_bay", h5="pems-bay.h5", loc="graph_sensor_locations_bay.csv", adj="adj_mx_bay.pkl",
            dist="distances_bay_2017.csv", log=get_logger("preprocess_pems_bay"))
