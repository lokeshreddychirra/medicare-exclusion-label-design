"""Shared paths, config loading and small helpers for the Medicare exclusion-label pipeline."""
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "cms_partd"
LEIE = DATA / "leie" / "UPDATED.csv"
PROC = DATA / "processed"
CODE = ROOT / "code"

FAMILIES = ["fraud", "cs", "lic", "other"]
FAMILY_TYPES = {
    "fraud": ["1128a1", "1128a3", "1128b1", "1128b7"],
    "cs": ["1128a4", "1128b3"],
    "lic": ["1128b4"],
}
FAMILY_NAMES = {"fraud": "Fraud-related", "cs": "Controlled-substance",
                "lic": "Licence-related", "other": "Other"}


def load_config(path=None):
    p = Path(path) if path else CODE / "config.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def raw_path(year):
    return RAW / f"partd_by_provider_{year}.csv"


def proc_path(kind, year):
    return PROC / f"{kind}_{year}.parquet"


def available_years(cfg_years=None):
    """Years with both processed features and labels."""
    ys = []
    for y in (cfg_years or [2019, 2020, 2021, 2022]):
        if proc_path("features", y).exists() and proc_path("labels", y).exists():
            ys.append(y)
    return ys


def get_logger(name, logfile=None):
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    lg.addHandler(sh)
    if logfile:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logfile, encoding="utf-8")
        fh.setFormatter(fmt)
        lg.addHandler(fh)
    return lg


def json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
