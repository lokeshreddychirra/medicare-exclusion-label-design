"""Shared-weight bootstrap reanalysis of finished runs (protocol amendment 12, items a, h, i).

  python reanalyse.py --root ../results --dataset partd --n-boot 1000 --out ../results/shared_v2

Replicate b draws one Poisson(1) weight per row key (largest idx over all loaded runs + 1)
(SeedSequence([20261118, b])). Every run uses w_b[idx] for its test rows, so all runs, seeds, models,
designs and roots are paired. Seed-mean metrics are formed per replicate; CIs and paired tests use them.
AUPRC and AUROC are tie-aware (one threshold per distinct score); P@k / R@k reuse
evaluate.metrics_from_weights (top-k = first k weighted slots of the run's own stable score order).
Inputs are scores, labels and row indices only; no identifiers.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA
from evaluate import metrics_from_weights

SEED_KEY = 20261118
KS = [100, 500, 1000]
RANK_METRICS = ["auprc", "auroc", "prevalence", "lift"] + [f"{a}@{k}" for k in KS for a in ("p", "r")]
CAL_METRICS = ["citl_diff", "citl_ratio", "brier", "brier_const", "bss",
               "top500_obs", "top500_pred", "top0.1pct_obs", "top0.1pct_pred"]
CAL_POINT_ONLY = ["cal_intercept", "cal_slope"]
PROC_DIR = {"partd": DATA / "processed", "partb": DATA / "partb" / "prepared"}


# ---------- run preparation ----------

class Run:
    pass


def table_size(dataset):
    import pyarrow.parquet as pq
    sizes = [pq.ParquetFile(p).metadata.num_rows for p in PROC_DIR[dataset].glob("features_*.parquet")]
    return max(sizes) if sizes else None


def prepare_run(rdir, label):
    m = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
    z = np.load(rdir / "preds.npz")
    idx, s, y = z["idx"], z["score"], z["y"].astype(np.int8)
    r = Run()
    r.root, r.design, r.model, r.seed = label, m["design"], m["model"], int(m["seed"])
    r.name = rdir.name
    r.calibrated = bool(m["calibrated"])
    r.n = len(y)
    r.max_idx = int(idx.max())
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    r.idx_sorted = idx[order].astype(np.int32)
    r.pos = np.flatnonzero(ys == 1)
    P = len(r.pos)
    r.P = P
    # tie groups: start / end (exclusive) of the group each positive sits in
    new = np.empty(r.n, bool)
    new[0] = True
    new[1:] = ss[1:] != ss[:-1]
    starts = np.flatnonzero(new)
    gs_all = starts[np.searchsorted(starts, r.pos, side="right") - 1]
    ends = np.concatenate([starts[1:], [r.n]])
    ge_all = ends[np.searchsorted(starts, r.pos, side="right") - 1]
    ug, jfirst = np.unique(gs_all, return_index=True)
    r.gs = ug
    r.ge = ge_all[jfirst]
    r.jfirst = jfirst
    r.jlast1 = np.concatenate([jfirst[1:], [P]])
    r.kperm = int(np.ceil(0.001 * r.n))
    r.ks = KS + ([r.kperm] if r.kperm not in KS else [])
    r.ks_all = sorted(set(r.ks))
    r.point = point_values(m, r, y, s)
    if r.calibrated:
        p = ss.astype(np.float64)
        r.p_sorted = p
        r.sq_sorted = (p - ys) ** 2
        r.point.update(calibration_point(y, s.astype(np.float64), order, r))
    return r


def point_values(m, r, y, s):
    mt = m["metrics"]
    pt = {k: float(mt[k]["value"]) for k in ("auprc", "auroc") + tuple(f"{a}@{k}" for k in KS for a in ("p", "r"))}
    pt["prevalence"] = float(m["prevalence"])
    pt["lift"] = pt["auprc"] / pt["prevalence"]
    return pt


def calibration_point(y, p, order, r):
    yf = y.astype(np.float64)
    mp, obs = float(p.mean()), float(yf.mean())
    brier = float(np.mean((p - yf) ** 2))
    bc = obs * (1 - obs)
    out = {"citl_diff": mp - obs, "citl_ratio": mp / obs if obs > 0 else np.nan,
           "brier": brier, "brier_const": bc, "bss": 1 - brier / bc}
    top500, topk = order[:500], order[:r.kperm]
    out["top500_obs"], out["top500_pred"] = float(yf[top500].mean()), float(p[top500].mean())
    out["top0.1pct_obs"], out["top0.1pct_pred"] = float(yf[topk].mean()), float(p[topk].mean())
    out["cal_intercept"], out["cal_slope"] = recalibration(yf, p)
    return out


def recalibration(y, p):
    """Unpenalised logistic regression of y on logit(clip(p)); Newton with step halving."""
    pc = np.clip(p, 1e-12, 1 - 1e-12)
    x = np.log(pc) - np.log1p(-pc)
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([0.0, 1.0])

    def nll(b):
        eta = X @ b
        return float(np.sum(np.logaddexp(0, eta) - y * eta))

    cur = nll(beta)
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(X @ beta)))
        g = X.T @ (y - mu)
        W = mu * (1 - mu)
        H = (X * W[:, None]).T @ X
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return np.nan, np.nan
        t = 1.0
        while t > 1e-6:
            new = nll(beta + t * step)
            if new <= cur + 1e-9:
                break
            t /= 2
        beta = beta + t * step
        done = abs(cur - new) < 1e-8 * max(1.0, abs(cur)) and t == 1.0
        cur = new
        if done:
            break
    return float(beta[0]), float(beta[1])


# ---------- one replicate on one run ----------

class Buf:
    def __init__(self, nmax):
        self.ws = np.empty(nmax, np.uint8)
        self.cs = np.empty(nmax + 1, np.int32)
        self.wf = np.empty(nmax, np.float64)


def replicate(r, w, buf):
    n = r.n
    ws = buf.ws[:n]
    np.take(w, r.idx_sorted, out=ws, mode="clip")
    cs = buf.cs[:n + 1]
    cs[0] = 0
    np.cumsum(ws, dtype=np.int32, out=cs[1:])
    W = float(cs[n])
    wp = ws[r.pos].astype(np.int64)
    cw = np.concatenate([[0], np.cumsum(wp)])
    Pw = float(cw[-1])
    Nw = W - Pw
    # tie-aware AUPRC / AUROC over groups that contain positives
    wpg = (cw[r.jlast1] - cw[r.jfirst]).astype(np.float64)
    tp_end = cw[r.jlast1].astype(np.float64)
    neg_end = cs[r.ge].astype(np.float64) - tp_end
    neg_tie = (cs[r.ge] - cs[r.gs]).astype(np.float64) - wpg
    Pd = max(Pw, 1.0)
    out = {"auprc": float(np.sum(wpg / Pd * tp_end / np.maximum(tp_end + neg_end, 1.0)))}
    out["auroc"] = float(np.sum(wpg * (Nw - neg_end + 0.5 * neg_tie)) / (Pd * max(Nw, 1.0)))
    out["prevalence"] = Pw / W
    out["lift"] = out["auprc"] / out["prevalence"] if Pw > 0 else np.nan
    # P@k, R@k: same weighted-slot definition as evaluate.metrics_from_weights
    cn = (cs[r.pos].astype(np.int64) - cw[:-1]).astype(np.float64)
    ks = r.ks_all
    rk = metrics_from_weights(wp[None, :], cn[None, :], np.array([Nw]), ks)
    for k in KS:
        out[f"p@{k}"] = float(rk[f"p@{k}"][0])
        out[f"r@{k}"] = float(rk[f"r@{k}"][0])
    if r.calibrated:
        wf = buf.wf[:n]
        wf[:] = ws
        mp = float(np.dot(wf, r.p_sorted)) / W
        brier = float(np.dot(wf, r.sq_sorted)) / W
        obs = Pw / W
        bc = obs * (1 - obs)
        out.update(citl_diff=mp - obs, citl_ratio=mp / obs if obs > 0 else np.nan,
                   brier=brier, brier_const=bc, bss=1 - brier / bc if bc > 0 else np.nan)
        for tag, k in (("top500", 500), ("top0.1pct", r.kperm)):
            out[f"{tag}_obs"] = float(rk[f"p@{k}"][0])
            m = int(np.searchsorted(cs, k, side="left"))  # first m rows carry weight >= k
            wk = ws[:m].astype(np.float64)
            wk[-1] -= cs[m] - k
            out[f"{tag}_pred"] = float(np.dot(wk, r.p_sorted[:m])) / k
    return out


def run_replicates(runs, n_boot, size, threads, log):
    metrics = {r: RANK_METRICS + (CAL_METRICS if r.calibrated else []) for r in runs}
    res = {r: {k: np.full(n_boot, np.nan) for k in metrics[r]} for r in runs}
    nmax = max(r.n for r in runs)
    bufs = [Buf(nmax) for _ in range(threads)]
    t0 = time.time()
    # each worker owns one buffer and a contiguous slice of runs
    chunks = [runs[i::threads] for i in range(threads)]

    def work(i, w, b):
        for r in chunks[i]:
            o = replicate(r, w, bufs[i])
            for k, v in o.items():
                res[r][k][b] = v

    with ThreadPoolExecutor(threads) as ex:
        for b in range(n_boot):
            w = np.random.default_rng(np.random.SeedSequence([SEED_KEY, b])).poisson(1.0, size).astype(np.uint8)
            list(ex.map(lambda i: work(i, w, b), range(threads)))
            if (b + 1) % 10 == 0 or b + 1 == n_boot:
                el = time.time() - t0
                log(f"replicate {b + 1}/{n_boot}  elapsed {el / 60:.1f} min  "
                    f"projected total {el / (b + 1) * n_boot / 60:.1f} min")
    return res


# ---------- summaries ----------

def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def pct(a):
    return np.nanpercentile(a, [2.5, 97.5])


def group_runs(runs):
    g = {}
    for r in runs:
        g.setdefault((r.root, r.design, r.model), []).append(r)
    return dict(sorted(g.items()))


def seed_means(groups, res, metric_keys):
    sm, pt = {}, {}
    for key, rs in groups.items():
        for k in metric_keys:
            if k in res[rs[0]]:
                sm[(key, k)] = np.mean([res[r][k] for r in rs], 0)
                pt[(key, k)] = float(np.mean([r.point[k] for r in rs]))
    return sm, pt


def summary_table(groups, res, cal=False):
    keys = CAL_METRICS + CAL_POINT_ONLY if cal else RANK_METRICS
    rows = []
    for key, rs in groups.items():
        if cal and not rs[0].calibrated:
            continue
        row = {"root": key[0], "design": key[1], "model": key[2], "n_seeds": len(rs), "n_test": rs[0].n,
               "n_pos_test": rs[0].P}
        for k in keys:
            v = np.array([r.point[k] for r in rs], float)
            row[f"{k}_mean"] = float(np.mean(v))
            row[f"{k}_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            if k in res[rs[0]]:
                b = np.mean([res[r][k] for r in rs], 0)
                row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = (float(x) for x in pct(b))
            else:
                row[f"{k}_ci_lo"] = row[f"{k}_ci_hi"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def paired_table(groups, res, spec):
    metrics = spec["metrics"]
    sm, pt = seed_means(groups, res, metrics)
    ref = spec["reference_model"]
    conf = spec["confirmatory"]
    cmodels = set(conf["models"])
    roots = sorted({k[0] for k in groups}, key=lambda x: list(dict.fromkeys(k[0] for k in groups)).index(x))
    rows = []

    def add(kind, kx, ky, family, sign=1):
        for mname in metrics:
            if (kx, mname) not in sm or (ky, mname) not in sm:
                continue
            d = sign * (sm[(kx, mname)] - sm[(ky, mname)])
            p = min(1.0, 2 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0))))
            lo, hi = pct(d)
            rows.append({"kind": kind, "family": family, "metric": mname,
                         "root_x": kx[0], "design_x": kx[1], "model_x": kx[2],
                         "root_y": ky[0], "design_y": ky[1], "model_y": ky[2],
                         "n_seeds_x": len(groups[kx]), "n_seeds_y": len(groups[ky]),
                         "diff_point": sign * (pt[(kx, mname)] - pt[(ky, mname)]),
                         "diff_boot_mean": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                         "p": p, "n_boot": len(d)})

    # model vs reference within each design and root (reference minus model)
    mvr = spec["model_vs_reference"]
    for root in roots:
        for design in mvr["designs"]:
            kref = (root, design, ref)
            if kref not in groups:
                continue
            for key in groups:
                if key[0] == root and key[1] == design and key[2] != ref:
                    fam = ("confirmatory" if root == roots[0] and design in conf["model_vs_reference_designs"]
                           and key[2] in cmodels else "exploratory")
                    add("model_vs_reference", kref, key, fam)
    # design contrasts, same model, within root
    for root in roots:
        for da, db in spec["design_contrasts"]:
            for key in groups:
                if key[0] == root and key[1] == da and (root, db, key[2]) in groups:
                    fam = ("confirmatory" if root == roots[0] and [da, db] in conf["design_contrasts"]
                           and key[2] in cmodels else "exploratory")
                    add("design_contrast", key, (root, db, key[2]), fam)
    # same design/model across the first two roots
    if spec["cross_root"]["enabled"] and len(roots) >= 2:
        for key in groups:
            if key[0] == roots[0] and (roots[1], key[1], key[2]) in groups:
                add("cross_root", key, (roots[1], key[1], key[2]), "exploratory")
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["p_holm"] = np.nan
    for _, ix in df.groupby(["family", "metric"]).groups.items():
        df.loc[ix, "p_holm"] = holm(df.loc[ix, "p"].values)
    return df


# ---------- main ----------

def parse_roots(items):
    pairs = []
    for it in items:
        label, _, path = it.partition("=") if "=" in it and not Path(it).exists() else ("", "", it)
        pairs.append((label, Path(path or it).resolve()))
    names = [p.name for _, p in pairs]
    out, seen = [], set()
    for label, path in pairs:
        if not label:
            label = path.name if len(set(names)) == len(names) else path.parent.name + "/" + path.name
        if label in seen:
            label += f"#{len(seen)}"
        seen.add(label)
        out.append((label, path))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", required=True, help="results dir, or label=dir; first root is the 'new' one")
    ap.add_argument("--dataset", choices=["partd", "partb"], required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs-glob", default="*__*__seed*")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--pairs", default=str(Path(__file__).with_name("reanalyse_pairs.json")))
    ap.add_argument("--reuse", action="store_true", help="reuse existing boot_shared files (skip replicates)")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "boot_shared").mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    roots = parse_roots(a.root)
    log("loading runs")
    runs = []
    for label, path in roots:
        for d in sorted(path.glob(a.runs_glob)):
            if (d / "metrics.json").exists() and (d / "preds.npz").exists():
                runs.append(prepare_run(d, label))
    if not runs:
        sys.exit("no runs found")
    # weight space: the largest row key over all loaded runs (pooled designs use year-offset keys, see data.KEY_STRIDE)
    size = max(r.max_idx for r in runs) + 1
    log(f"{len(runs)} runs, weight space {size}, {a.n_boot} replicates")

    def fname(r):
        tag = f"{r.root.replace('/', '_').replace('#', '_')}__" if len(roots) > 1 else ""
        return out / "boot_shared" / f"{tag}{r.name}.npz"

    if a.reuse and all(fname(r).exists() for r in runs):
        res = {r: {k: v for k, v in np.load(fname(r)).items()} for r in runs}
    else:
        res = run_replicates(runs, a.n_boot, size, a.threads, log)
        for r in runs:
            np.savez_compressed(fname(r), **res[r])
    groups = group_runs(runs)
    summary_table(groups, res).to_csv(out / "summary_shared.csv", index=False)
    spec = json.loads(Path(a.pairs).read_text(encoding="utf-8"))
    paired_table(groups, res, spec).to_csv(out / "paired_shared.csv", index=False)
    summary_table(groups, res, cal=True).to_csv(out / "calibration_extras.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
