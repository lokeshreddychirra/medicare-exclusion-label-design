"""Run the full experiment grid (designs x models x seeds). Resumable: finished runs are skipped.

  python run_all.py                       # full grid from config.json
  python run_all.py --designs B --models lightgbm --seeds 0
  python run_all.py --interim             # design B -> Bi (train 2019 only; use while 2020-21 are missing)
  python run_all.py --smoke               # tiny end-to-end test into ../smoke/results
Added designs (Afau, Agrp, Brel, Btrajrel, Bnosens, Btrajnosens) take their models from design_params.json
"models_by_design" (LightGBM only by default) and their parameters from the same file. A new grid can be written
elsewhere with --out-root (for example ../results_v3).
Outputs per run: <out>/<design>__<model>__seed<k>/{metrics.json,preds.npz,boot.npz}; logs in <out>/logs.
Nothing written contains an NPI or name (preds are keyed by row index of the processed table).
"""
import argparse
import gc
import json
import time
import traceback
from pathlib import Path

import numpy as np

import data as D
import models as M
from common import ROOT, get_logger, json_default, load_config
from evaluate import evaluate_run

DEEP = ["mlp", "resnet", "ft"]


def apply_smoke(cfg):
    cfg["n_boot"] = 100
    cfg["train_neg_target"] = 4000
    cfg["logreg"]["C_grid"] = [0.1]
    cfg["logreg"]["max_iter"] = 100
    cfg["lightgbm"].update({"num_boost_round": 40, "early_stopping_rounds": 10})
    for k in DEEP:
        cfg[k]["epochs"] = 2
        cfg[k]["patience"] = 2
    return cfg


def run_name(design, model, seed):
    return f"{design}__{model}__seed{seed}"


def expand_models(cfg, models, seeds):
    """-> list of (model_name, seed, prior_mult). nnpu expands into main + sensitivity runs."""
    jobs = []
    for m in models:
        if m == "nnpu":
            jobs += [("nnpu", s, 1.0) for s in seeds]
            sens = cfg["nnpu_sensitivity"]
            for mult in sens["prior_mults"]:
                jobs += [(f"nnpu_pi{mult:g}", s, mult) for s in sens["seeds"] if s in seeds]
        else:
            jobs += [(m, s, 1.0) for s in seeds]
    return jobs


def choose_backbone(out, design, log, override=None):
    """Best deep model by mean validation AUROC (AUPRC when a run has no AUROC); design B preferred, falls back to A."""
    if override:
        return override
    sel = out / "nnpu_backbone.json"
    for d in [design, "B", "Bi", "A"]:  # B preferred: entity-disjoint, time-correct validation
        recs = {k: [json.loads(p.read_text()) for p in out.glob(f"{d}__{k}__seed*/metrics.json")] for k in DEEP}
        if not all(recs.values()):
            continue
        use_auroc = all(r.get("val_auroc") is not None for rs in recs.values() for r in rs)
        key = "val_auroc" if use_auroc else "val_auprc"
        sc = {k: float(np.mean([r[key] for r in rs])) for k, rs in recs.items()}
        best = max(sc, key=sc.get)
        sel.write_text(json.dumps({"selected_on_design": d, "selection_metric": key, f"mean_{key}": sc,
                                   "backbone": best}, indent=1))
        log.info("nnPU backbone = %s (mean %s %s, design %s)", best, key, sc, d)
        return best
    raise RuntimeError("nnPU needs all deep models (mlp, resnet, ft) trained first, or --nnpu-backbone")


def run_one(design, model, seed, parts, cfg, out, mult, backbone, log):
    rdir = out / run_name(design, model, seed)
    rdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = M.fit_model(model, parts["train"], parts["val"], parts["test"], cfg, seed, log,
                      nnpu_backbone=backbone, prior_mult=mult)
    t1 = time.time()
    test = parts["test"]
    ev, boot = evaluate_run(test.y, res["score"], test.fam, test.meta, cfg["topk"], cfg["n_boot"], seed,
                            calibrated=res["calibrated"], sens=test.sens)
    log.info("test AUPRC=%.4f AUROC=%.4f P@500=%.4f", ev["metrics"]["auprc"]["value"],
             ev["metrics"]["auroc"]["value"], ev["metrics"]["p@500"]["value"])
    rec = {"design": design, "model": model, "seed": seed, "design_info": parts["info"],
           "n_train": len(parts["train"]), "n_train_pos": int(parts["train"].y.sum()),
           "val_auprc": res["val_auprc"], "val_auroc": res.get("val_auroc"), "n_params": res["n_params"], "extra": res["extra"],
           "timing": {"train_seconds": res["train_seconds"], "predict_seconds": res["predict_seconds"],
                      "predict_ms_per_1000_rows": 1000 * res["predict_seconds"] / len(test) * 1000,
                      "eval_seconds": time.time() - t1, "wall_seconds": time.time() - t0},
           **ev}
    np.savez_compressed(rdir / "preds.npz", idx=test.idx, score=res["score"], y=test.y,
                        fam=test.fam.astype(np.int8))
    np.savez_compressed(rdir / "boot.npz", **{k: np.asarray(v, np.float32) for k, v in boot.items()})
    (rdir / "metrics.json").write_text(json.dumps(rec, default=json_default, indent=1), encoding="utf-8")  # last: marks completion
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--designs", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--interim", action="store_true", help="design B -> Bi (train 2019 only)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--nnpu-backbone", default=None, choices=DEEP)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--list", action="store_true", help="print the job list and exit")
    ap.add_argument("--dataset", default="partd", choices=["partd", "partb"],
                    help="partb: processed tables from data/partb/prepared, results under ../partb_run/")
    a = ap.parse_args()
    cfg = load_config(a.config)
    D.set_dataset(a.dataset)
    if a.smoke:
        cfg = apply_smoke(cfg)
    if a.n_boot:
        cfg["n_boot"] = a.n_boot
    base = ROOT if a.dataset == "partd" else ROOT / "partb_run"
    out = Path(a.out_root) if a.out_root else (base / "smoke" / "results" if a.smoke else base / "results")
    designs = a.designs or cfg["designs"]
    if a.interim:
        designs = ["Bi" if d == "B" else d for d in designs]
    models = a.models or cfg["models"]
    seeds = a.seeds if a.seeds is not None else cfg["seeds"]
    if a.smoke and a.seeds is None:
        seeds = seeds[:1] if not a.designs else seeds
    by_design = D.design_params()["models_by_design"]

    def jobs_for(design):
        if design in by_design:  # added designs: config-independent model list
            return expand_models(cfg, [m for m in by_design[design] if m in models or a.models is None], seeds)
        if design == "Btraj":  # secondary arm: only the models listed in config traj_arm
            return expand_models(cfg, [m for m in cfg["traj_arm"]["models"] if m in models or a.models is None], seeds)
        return expand_models(cfg, models, seeds)
    log = get_logger("run_all", out / "logs" / "run_all.log")
    log.info("out=%s designs=%s jobs=%s smoke=%s", out, designs, {d: len(jobs_for(d)) for d in designs}, a.smoke)
    if a.list:
        for d in designs:
            for m, s, _ in jobs_for(d):
                print(run_name(d, m, s), "DONE" if (out / run_name(d, m, s) / "metrics.json").exists() else "todo")
        return
    n_done = n_fail = 0
    for design in designs:
        jobs = jobs_for(design)
        todo = [(m, s, mu) for m, s, mu in jobs if not (out / run_name(design, m, s) / "metrics.json").exists()]
        if not todo:
            log.info("design %s: all %d runs already done", design, len(jobs))
            continue
        t0 = time.time()
        parts = D.make_design(design, cfg, smoke_neg=20000 if a.smoke else None, log=log)
        log.info("design %s data ready in %.0fs", design, time.time() - t0)
        # deep models first, nnPU last (it needs the backbone choice)
        todo.sort(key=lambda j: j[0].startswith("nnpu"))
        for m, s, mu in todo:
            rn = run_name(design, m, s)
            rlog = get_logger(rn, out / "logs" / f"{rn}.log")
            try:
                bb = choose_backbone(out, design, rlog, a.nnpu_backbone) if m.startswith("nnpu") else None
                t1 = time.time()
                rec = run_one(design, m, s, parts, cfg, out, mu, bb, rlog)
                log.info("%s done in %.0fs (AUPRC %.4f)", rn, time.time() - t1, rec["metrics"]["auprc"]["value"])
                n_done += 1
            except Exception:
                n_fail += 1
                log.error("%s FAILED\n%s", rn, traceback.format_exc())
            gc.collect()
        del parts
        gc.collect()
    log.info("finished: %d done, %d failed", n_done, n_fail)


if __name__ == "__main__":
    main()
