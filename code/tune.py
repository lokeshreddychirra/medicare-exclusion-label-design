"""Equal-budget hyper-parameter search (protocol amendment 12b).

  python tune.py                                  # all four families, 6 trials each, results/tuning/
  python tune.py --families mlp resnet --threads 6
  python tune.py --smoke                          # tiny end-to-end test into <repo>/scratch/tune_smoke

Each family (lightgbm, mlp, resnet, ft) gets n trials: trial 0 is the v2 default, trials 1.. are drawn at random from
tune_space.json with np.random.default_rng(2026) (the draws do not depend on --families or --n-trials). Every trial is
fitted on design B, seed 0, train and validation years only; the test year is never scored here. Selection is by
validation AUROC (deep models: all validation positives plus a fixed 200,000-negative subsample, LayerNorm, validation
every quarter epoch; LightGBM: full validation set). One JSON per trial under results/tuning/ (resumable) and a log
file; when every family has all its trials, config_v3.json is written = config_v2.json with the chosen parameters.
"""
import argparse
import copy
import hashlib
import json
import time
import traceback
from pathlib import Path

import numpy as np

import data as D
import models as M
from common import CODE, ROOT, get_logger, json_default, load_config

FAMILIES = ["lightgbm", "mlp", "resnet", "ft"]
DEEP = ["mlp", "resnet", "ft"]
RECIPE = {"norm": "layer", "val_every_frac": 0.25, "val_sub_neg": 50000, "patience": 8}  # patience in quarter-epoch checks (2 epochs)
SPACE_PATH = CODE / "tune_space.json"
SCRATCH_SMOKE = ROOT / "scratch" / "tune_smoke"


def derive(fam, params):
    if fam == "ft":
        params["d_ff"] = 2 * params["d_token"]
    return params


def draw_trials(space, base, n_trials):
    """-> {family: [params, ...]}; trial 0 = v2 default values of the searched keys. All five random draws per
    family are always made, in a fixed family order, so a family's trials never depend on the CLI selection."""
    rng = np.random.default_rng(space["rng_seed"])
    out = {}
    for fam in FAMILIES:
        keys = list(space[fam])
        first = derive(fam, {k: copy.deepcopy(base[fam][k]) for k in keys})
        seen, trials = [first], [first]
        while len(trials) < space["n_trials"]:
            for _ in range(200):
                p = derive(fam, {k: copy.deepcopy(space[fam][k][int(rng.integers(len(space[fam][k])))]) for k in keys})
                if p not in seen:
                    break
            seen.append(p)
            trials.append(p)
        out[fam] = trials[:n_trials]
    return out


def trial_cfg(base, fam, params, threads, smoke):
    cfg = copy.deepcopy(base)
    cfg["threads"] = threads
    cfg["lightgbm"]["num_threads"] = threads
    if smoke:
        cfg["train_neg_target"] = 4000
        cfg["lightgbm"].update({"num_boost_round": 40, "early_stopping_rounds": 10})
        for k in DEEP:
            cfg[k]["epochs"] = 2
            cfg[k]["patience"] = 2
    cfg[fam].update(copy.deepcopy(params))
    if fam in DEEP:
        cfg[fam].update(RECIPE)
        if smoke:
            cfg[fam]["val_sub_neg"] = 5000
    return cfg


def run_trial(fam, tid, params, parts, base, threads, smoke, out, log):
    cfg = trial_cfg(base, fam, params, threads, smoke)
    val = parts["val"]
    dummy = val.take(np.arange(min(1000, len(val))))  # fit_model scores one extra set; never the test year
    t0 = time.time()
    res = M.fit_model(fam, parts["train"], val, dummy, cfg, 0, log)
    ex = res["extra"]
    rec = {"trial": tid, "family": fam, "params": params, "val_auroc": res["val_auroc"], "val_auprc": res["val_auprc"],
           "val_set": "full" if fam == "lightgbm" else "subsample", "train_seconds": res["train_seconds"],
           "wall_seconds": time.time() - t0, "threads": threads, "n_params": res["n_params"],
           "detail": {k: ex[k] for k in ("best_iteration", "rounds_run", "epochs_run", "best_epoch", "best_check_epoch",
                                          "val_full_auroc", "val_full_auprc", "n_val_rows_used", "n_val_pos_used") if k in ex}}
    (out / f"{tid}.json").write_text(json.dumps(rec, default=json_default, indent=1), encoding="utf-8")
    return rec


def load_done(out, fam, n):
    recs = []
    for i in range(n):
        p = out / f"{fam}__t{i}.json"
        if not p.exists():
            return None
        recs.append(json.loads(p.read_text(encoding="utf-8")))
    return recs


def finalize(base, space, space_hash, n_trials, out, config_out, log):
    chosen, table = {}, {}
    for fam in FAMILIES:
        recs = load_done(out, fam, n_trials)
        if recs is None:
            log.info("finalize: %s incomplete, config not written", fam)
            return False
        best = max(recs, key=lambda r: (r["val_auroc"], -int(r["trial"].split("__t")[1])))
        chosen[fam] = best
        table[fam] = [{"trial": r["trial"], "val_auroc": r["val_auroc"], "params": r["params"]} for r in recs]
    cfg = copy.deepcopy(base)
    for fam, r in chosen.items():
        cfg[fam].update(copy.deepcopy(r["params"]))
        if fam in DEEP:
            cfg[fam].update(RECIPE)
    cfg["tuning"] = {"protocol": "amendment 12b", "space_file": "tune_space.json", "space_sha256": space_hash,
                     "space_written": space["written"], "design": space["design"], "fit_seed": space["fit_seed"],
                     "n_trials": n_trials, "selection": space["selection"],
                     "chosen": {f: {"trial": r["trial"], "val_auroc": r["val_auroc"], "val_set": r["val_set"]}
                                for f, r in chosen.items()},
                     "trials": table}
    config_out.write_text(json.dumps(cfg, default=json_default, indent=2) + "\n", encoding="utf-8")
    log.info("finalize: wrote %s; chosen %s", config_out, {f: r["trial"] for f, r in chosen.items()})
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=FAMILIES, choices=FAMILIES)
    ap.add_argument("--n-trials", type=int, default=None)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="tiny data, 2 trials per family, into scratch/tune_smoke")
    ap.add_argument("--base-config", default=str(CODE / "config_v2.json"))
    ap.add_argument("--space", default=str(SPACE_PATH))
    ap.add_argument("--out-dir", default=None, help="default results/tuning (smoke: scratch/tune_smoke)")
    ap.add_argument("--config-out", default=None, help="default code/config_v3.json (smoke: <out-dir>/config_v3.json)")
    a = ap.parse_args()
    space_text = Path(a.space).read_text(encoding="utf-8")
    space = json.loads(space_text)
    space_hash = hashlib.sha256(space_text.encode("utf-8")).hexdigest()[:16]
    base = load_config(a.base_config)
    n_trials = a.n_trials or (2 if a.smoke else space["n_trials"])
    if not 1 <= n_trials <= space["n_trials"]:
        raise SystemExit(f"--n-trials must be 1..{space['n_trials']}")
    out = Path(a.out_dir) if a.out_dir else (SCRATCH_SMOKE if a.smoke else ROOT / "results" / "tuning")
    out.mkdir(parents=True, exist_ok=True)
    config_out = Path(a.config_out) if a.config_out else (out / "config_v3.json" if a.smoke else CODE / "config_v3.json")
    log = get_logger("tune", out / "tune.log")
    log.info("tune: families=%s n_trials=%d threads=%d smoke=%s space_sha=%s out=%s", a.families, n_trials, a.threads,
             a.smoke, space_hash, out)
    trials = draw_trials(space, base, n_trials)
    todo = [(f, i) for f in FAMILIES if f in a.families for i in range(n_trials)
            if not (out / f"{f}__t{i}.json").exists()]
    log.info("%d trials to run, %d already done", len(todo), len(a.families) * n_trials - len(todo))
    if todo:
        parts = D.make_design("B", base, smoke_neg=20000 if a.smoke else None, log=log)
        parts.pop("test")  # never used here
        log.info("design B train n=%d pos=%d; val n=%d pos=%d", len(parts["train"]), int(parts["train"].y.sum()),
                 len(parts["val"]), int(parts["val"].y.sum()))
        for fam, i in todo:
            tid = f"{fam}__t{i}"
            log.info("%s params=%s", tid, json.dumps(trials[fam][i]))
            try:
                rec = run_trial(fam, tid, trials[fam][i], parts, base, a.threads, a.smoke, out, log)
                log.info("%s done in %.0fs: val AUROC=%.4f AUPRC=%.4f (%s)", tid, rec["wall_seconds"], rec["val_auroc"],
                         rec["val_auprc"], rec["val_set"])
            except Exception:
                log.error("%s FAILED\n%s", tid, traceback.format_exc())
    finalize(base, space, space_hash, n_trials, out, config_out, log)


if __name__ == "__main__":
    main()
