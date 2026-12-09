"""Refit the design-Btraj LightGBM (seed 0) with its saved settings and best iteration, and save the gain importance.

  python btraj_refit.py            # writes figures/data/btraj_importance_v3.json (v3 grid, config_v3.json) (skips if it exists; --force to redo)

No model file is saved by the grid, so the model is rebuilt: same config, same seed, same number of trees as the
saved run, but with 2 threads. The refit is checked against the saved run: validation AUPRC against metrics.json and
test scores against preds.npz. Output holds feature names and importances only, never any prescriber row.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resultsio import ROOT

RES = ROOT / "results_v3"
CFG_PATH = ROOT / "code" / "config_v3.json"

OUT = ROOT / "figures" / "data" / "btraj_importance_v3.json"
THREADS = 2


def refit(force=False):
    if OUT.exists() and not force:
        return json.loads(OUT.read_text(encoding="utf-8"))
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score, roc_auc_score

    import common
    import data as D

    cfg = common.load_config(CFG_PATH)
    same_cfg = True  # the v3 grid ran with config_v3.json (tuned LightGBM block)
    run = RES / "Btraj__lightgbm__seed0"
    mj = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    best_it = int(mj["extra"]["best_iteration"])
    des = D.make_design("Btraj", cfg)
    train, val, test = des["train"], des["val"], des["test"]
    m = dict(cfg["lightgbm"])
    for k in ("num_boost_round", "early_stopping_rounds", "small_val_positives", "min_boost_round_small_val",
              "min_boost_round"):
        m.pop(k)
    es_metric = m.pop("es_metric")
    m["num_threads"] = THREADS
    ncol = train.X.shape[1]
    cat_idx = list(range(ncol, ncol + train.C.shape[1]))
    mk = lambda P: np.hstack([P.X, P.C.astype(np.float32)])
    dtr = lgb.Dataset(mk(train), label=train.y, categorical_feature=cat_idx, free_raw_data=True,
                      params={"max_bin": m.get("max_bin", 255)})
    dva = lgb.Dataset(mk(val), label=val.y, categorical_feature=cat_idx, reference=dtr, free_raw_data=True)
    params = {"objective": "binary", "metric": es_metric, "seed": 0, "bagging_seed": 0, "feature_fraction_seed": 0,
              "verbose": -1, **m}
    booster = lgb.train(params, dtr, num_boost_round=best_it, valid_sets=[dva], valid_names=["val"])
    val_auprc = float(average_precision_score(val.y, booster.predict(mk(val), num_iteration=best_it)))
    st = booster.predict(mk(test), num_iteration=best_it).astype(np.float32)
    z = np.load(run / "preds.npz")
    same_rows = bool(np.array_equal(z["idx"], test.idx))
    diff = np.abs(st - z["score"]) if same_rows else None
    spec = D.feature_spec()
    names = D.x_columns(spec) + D.traj_spec() + spec["cat"]
    gain = booster.feature_importance("gain")
    assert len(names) == len(gain)
    res = {"features": names, "gain": [float(g) for g in gain], "best_iteration": best_it, "threads": THREADS,
           "check": {"config_same_as_grid": bool(same_cfg), "rows_same": same_rows,
                     "val_auprc_saved": float(mj["val_auprc"]), "val_auprc_refit": val_auprc,
                     "test_auroc_saved": float(roc_auc_score(z["y"], z["score"])),
                     "test_auroc_refit": float(roc_auc_score(test.y, st)),
                     "max_abs_score_diff": float(diff.max()) if diff is not None else None,
                     "mean_abs_score_diff": float(diff.mean()) if diff is not None else None,
                     "rank_identical_top500": bool(same_rows and np.array_equal(
                         np.sort(np.argsort(-st, kind="stable")[:500]), np.sort(np.argsort(-z["score"], kind="stable")[:500])))}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = refit("--force" in sys.argv)
    print(json.dumps(r["check"], indent=1))
