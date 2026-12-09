"""Simple non-learned baselines for design B (protocol amendment 12, item f).

Each baseline gives one score per 2022 test row, is evaluated through evaluate.evaluate_run exactly as
run_all.run_one does, and is written to <results>/B__base_<name>__seed0/{metrics.json,preds.npz,boot.npz}
so the aggregation scripts pick it up like any other model (calibrated = False).

  base_prior   exclusion rate of the prescriber-type x state cell in the training years (2019-2020 rows of
               design B), shrunk toward the overall training rate (add-m smoothing):
                   rate_cell = (pos_cell + m * p0) / (n_cell + m),   p0 = overall training rate,  m = 1 / p0
               The prior therefore carries one expected positive. A cell with 0 positives and n_cell << m rows
               (a tiny or unseen cell) gets about p0; a large cell with 0 positives falls well below p0.
  base_volume  total claims (Part D: log_tot_clms; Part B: log_tot_srvcs, total services).
  base_opioid  opioid prescribing rate peer z-score (z_opioid_rate); prescribers with no opioid claims have no
               value and rank last. Not available for Part B (no opioid measure): skipped there.
  base_drop    relative year-over-year drop in total claims (Part B: services): score = -(claims / prior-year
               claims), from the trajectory table (r_clms / r_srvcs). Prescribers new in the data year, or with
               a missing ratio, get the median score of the others.

No identifiers are read or written: rows are handled by position, outputs are keyed by the row index.

  python baselines.py                        # Part D, all four baselines
  python baselines.py --dataset partb        # Part B (results under ../partb_run/results)
  python baselines.py --names prior volume --force
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import numpy as np
from sklearn.metrics import average_precision_score

import data as D
from common import ROOT, get_logger, json_default, load_config
from evaluate import evaluate_run

NAMES = ["prior", "volume", "opioid", "drop"]
VOLUME_COL = {"partd": "log_tot_clms", "partb": "log_tot_srvcs"}
OPIOID_COL = {"partd": "z_opioid_rate", "partb": None}
DROP_COL = {"partd": "r_clms", "partb": "r_srvcs"}


def cell_key(C):
    """type x state cell id from the (state, type, ruca) code columns."""
    return C[:, 1] * 1000 + C[:, 0]


def prior_score(train, parts):
    """Shrunk cell rates fitted on `train`, returned for each part in `parts`."""
    p0 = float(train.y.mean())
    m = 1.0 / p0
    key = cell_key(train.C)
    n = np.bincount(key, minlength=int(key.max()) + 1).astype(float)
    pos = np.bincount(key, weights=train.y.astype(float), minlength=len(n))
    rate = (pos + m * p0) / (n + m)  # n = 0 -> p0

    def apply(p):
        k = cell_key(p.C)
        out = np.full(len(k), p0)
        ok = k < len(rate)
        out[ok] = rate[k[ok]]
        return out
    info = {"p0": p0, "m": m, "n_cells": int((n > 0).sum()), "train_rows": int(len(key))}
    return [apply(p) for p in parts], info


def fill_low(v):
    """NaN -> just below the lowest observed value (they rank last)."""
    v = v.astype(np.float64)
    bad = ~np.isfinite(v)
    if bad.all():
        raise ValueError("score column is entirely missing")
    v[bad] = np.nanmin(v[~bad]) - 1.0
    return v


def column(part, cols, name):
    return part.X[:, cols.index(name)]


def baseline_scores(name, parts, dataset, cols, log):
    """parts = (train, val, test). Returns ([val_score, test_score], extra) or None if not available."""
    train, val, test = parts
    if name == "prior":
        (sv, st), info = prior_score(train, [val, test])
        return [sv, st], info
    if name == "volume":
        c = VOLUME_COL[dataset]
        return [fill_low(column(p, cols, c)) for p in (val, test)], {"column": c}
    if name == "opioid":
        c = OPIOID_COL[dataset]
        if c is None:
            log.info("base_opioid: no opioid measure in %s, skipped", dataset)
            return None
        return [fill_low(column(p, cols, c)) for p in (val, test)], {"column": c}
    if name == "drop":
        c = DROP_COL[dataset]
        out = []
        for p in (val, test):
            r = column(p, cols, c).astype(np.float64)
            s = -r
            ok = np.isfinite(s)
            s[~ok] = np.median(s[ok])
            out.append(s)
        return out, {"column": c, "score": "-(current / prior year)", "new_or_missing_filled_with_median": True}
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset", default="partd", choices=["partd", "partb"])
    ap.add_argument("--names", nargs="*", choices=NAMES, default=NAMES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--force", action="store_true", help="overwrite finished runs")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.n_boot:
        cfg["n_boot"] = a.n_boot
    D.set_dataset(a.dataset)
    base = ROOT if a.dataset == "partd" else ROOT / "partb_run"
    out = Path(a.out_root) if a.out_root else base / "results"
    log = get_logger("baselines", out / "logs" / "baselines.log")
    todo = [n for n in a.names if a.force or not (out / f"B__base_{n}__seed{a.seed}" / "metrics.json").exists()]
    if not todo:
        log.info("all baselines already done")
        return
    # Btraj loads the base columns first and the trajectory columns after them; rows are identical to design B.
    parts = D.make_design("Btraj", cfg, log=log)
    spec = D.feature_spec()
    cols = D.x_columns(spec) + D.traj_spec()
    train, val, test = parts["train"], parts["val"], parts["test"]
    info = dict(parts["info"])
    info["feature_set"] = "none (non-learned baseline)"
    for name in todo:
        t0 = time.time()
        got = baseline_scores(name, (train, val, test), a.dataset, cols, log)
        if got is None:
            continue
        (sv, st), extra = got
        model = f"base_{name}"
        rdir = out / f"B__{model}__seed{a.seed}"
        rdir.mkdir(parents=True, exist_ok=True)
        val_auprc = float(average_precision_score(val.y, sv))
        ev, boot = evaluate_run(test.y, st, test.fam, test.meta, cfg["topk"], cfg["n_boot"], a.seed,
                                calibrated=False, sens=test.sens)
        log.info("%s: test AUPRC=%.4f AUROC=%.4f P@500=%.4f (val AUPRC %.4f)", model,
                 ev["metrics"]["auprc"]["value"], ev["metrics"]["auroc"]["value"],
                 ev["metrics"]["p@500"]["value"], val_auprc)
        rec = {"design": "B", "model": model, "seed": a.seed, "design_info": info,
               "n_train": len(train), "n_train_pos": int(train.y.sum()),
               "val_auprc": val_auprc, "n_params": 0, "extra": extra,
               "timing": {"train_seconds": 0.0, "predict_seconds": 0.0, "predict_ms_per_1000_rows": 0.0,
                          "eval_seconds": time.time() - t0, "wall_seconds": time.time() - t0},
               **ev}
        np.savez_compressed(rdir / "preds.npz", idx=test.idx, score=st, y=test.y, fam=test.fam.astype(np.int8))
        np.savez_compressed(rdir / "boot.npz", **{k: np.asarray(v, np.float32) for k, v in boot.items()})
        (rdir / "metrics.json").write_text(json.dumps(rec, default=json_default, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
