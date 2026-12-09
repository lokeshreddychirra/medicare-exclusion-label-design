"""Shared helpers for make_numbers.py, make_tables.py and make_figures.py.

Everything here reads saved results only. Confidence intervals and paired tests come ONLY from the shared-weight
bootstrap files written by reanalyse.py (<root>/shared/summary_shared.csv, paired_shared.csv, calibration_extras.csv;
<root>/shared_v2/ for the v2 results). The per-seed boot.npz intervals of the first pipeline were wrong and are not read.
Per-run metrics.json files are read for sizes, timing, selection scores and design records, and preds.npz for curves.
No identifiers are handled: only aggregates and prescriber-level scores without any id.

Command line (shared by the three make_* scripts):
  --root DIR          results directory (default results_v3 when it holds shared/summary_shared.csv, else results)
  --partb-root DIR    Part B results directory (default partb_run/results)
  --shared-dir DIR    override <root>/shared (or shared_v2)
  --extra-dir DIR     override <root>/extra (outputs of extra_analyses.py)
  --extra-runs LABEL=DIR   extra folder of run directories, whose rows carry root LABEL in the shared csv (repeatable)
  --primary-label L, --v2-label L   override which csv root labels are 'this paper' and 'v2'
  --tuning-dir DIR    tuning trials (default results/tuning)
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V2_RES = ROOT / "results"
FIGDIR = ROOT / "figures"
MANDIR = ROOT / "manuscript"
TABDIR = MANDIR / "tables"
SCRATCH = ROOT / "scratch"
CODE = ROOT / "code"

MODELS = ["logreg", "lightgbm", "mlp", "resnet", "ft", "nnpu"]
DEEP = ["mlp", "resnet", "ft"]
BASELINES = ["base_prior", "base_volume", "base_opioid", "base_drop"]
DESIGNS = ["A", "B", "Btraj"]
ALL_DESIGNS = ["Afau", "Agrp", "A", "B", "Btraj", "Brel", "Btrajrel", "Bnosens", "Btrajnosens"]
FAMILIES = ["fraud", "cs", "lic", "other"]
MODEL_LABEL = {"logreg": "Logistic regression", "lightgbm": "LightGBM", "mlp": "MLP", "resnet": "ResNet-MLP",
               "ft": "FT-Transformer", "nnpu": "nnPU",
               "base_prior": "Specialty-state exclusion rate", "base_volume": "Total claims",
               "base_opioid": "Opioid rate (peer z-score)", "base_drop": "Year-over-year claim drop"}
FAMILY_LABEL = {"fraud": "Fraud-related", "cs": "Controlled-substance", "lic": "License-related", "other": "Other"}
DESIGN_LABEL = {"Afau": "Prior-work label, random split", "Agrp": "Prior-work label, NPI-grouped split",
                "A": "Single-year, ever excluded", "B": "Time-correct", "Btraj": "Time-correct + trajectory",
                "Brel": "Release-aligned", "Btrajrel": "Release-aligned + trajectory",
                "Bnosens": "Time-correct, no state or race", "Btrajnosens": "Time-correct + trajectory, no state or race"}
KS = [100, 500, 1000]
GROUPINGS = {"paper": "Paper grouping", "mandatory_vs_permissive": "Mandatory vs permissive", "alt_fraud": "FAU-style fraud set"}

CFG = {}
DATASETS = {}
_CACHE = {}


def warn(msg):
    print(f"WARNING: {msg}", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- configuration
def parser(description=None):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--root", default=None, help="results directory (default results_v3 if it has shared results, else results)")
    ap.add_argument("--partb-root", default=None, help="Part B results directory (default partb_run/results)")
    ap.add_argument("--shared-dir", default=None)
    ap.add_argument("--extra-dir", default=None)
    ap.add_argument("--extra-runs", action="append", default=[], help="LABEL=DIR")
    ap.add_argument("--primary-label", default=None)
    ap.add_argument("--v2-label", default="v2")
    ap.add_argument("--tuning-dir", default=None)
    return ap


def _shared_of(root):
    for n in ("shared", "shared_v2"):
        if (Path(root) / n / "summary_shared.csv").exists():
            return Path(root) / n
    return Path(root) / "shared"


def configure(argv=None, extra=None):
    """Parse the common options, fill DATASETS, return the namespace. `extra(ap)` may add script options."""
    ap = parser()
    if extra:
        extra(ap)
    a = ap.parse_args(argv)
    r3 = ROOT / "results_v3"
    root = Path(a.root) if a.root else (r3 if (r3 / "shared" / "summary_shared.csv").exists() else V2_RES)
    root = root if root.is_absolute() else (Path.cwd() / root)
    pb = Path(a.partb_root) if a.partb_root else ROOT / "partb_run" / "results"
    pb = pb if pb.is_absolute() else (Path.cwd() / pb)
    extra_runs = []
    for item in a.extra_runs:
        lab, _, p = item.partition("=")
        if not p:
            lab, p = Path(item).name, item
        extra_runs.append((Path(p), lab))
    CFG.update(root=root, partb=pb, extra_runs=extra_runs, primary_label=a.primary_label, v2_label=a.v2_label,
               tuning=Path(a.tuning_dir) if a.tuning_dir else V2_RES / "tuning")
    sd = Path(a.shared_dir) if a.shared_dir else _shared_of(root)
    DATASETS.clear()
    DATASETS["partd"] = {"res": root, "shared": sd, "extra": Path(a.extra_dir) if a.extra_dir else root / "extra",
                         "labels": _first_existing([root / "label_counts.csv", V2_RES / "label_counts.csv"]),
                         "designs_csv": _first_existing([root / "label_counts_designs.csv", V2_RES / "label_counts_designs.csv"]),
                         "proc": ROOT / "data" / "processed", "name": "Part D", "extra_runs": extra_runs}
    DATASETS["partb"] = {"res": pb, "shared": _shared_of(pb), "extra": pb / "extra",
                         "labels": _first_existing([pb / "label_counts_partb.csv", V2_RES / "partb_checks" / "label_counts_partb.csv"]),
                         "designs_csv": None, "proc": ROOT / "data" / "partb" / "prepared", "name": "Part B", "extra_runs": []}
    _CACHE.clear()
    return a


def _first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    return paths[0]


def _csv(path):
    path = Path(path) if path else None
    return pd.read_csv(path) if path is not None and path.exists() else None


# ----------------------------------------------------------------------------- formatting
def _sig(x, n):
    """Decimal string with n significant figures (never scientific notation)."""
    if x == 0:
        return "0"
    digits = max(0, n - 1 - int(math.floor(math.log10(abs(x)))))
    return f"{x:.{digits}f}"


def _neg(s):
    return "$-$" + s[1:] if s.startswith("-") else s


def f3(x):
    """AUROC and other proportions: three decimals; two significant figures if that would show 0.000."""
    if x == 0:
        return "0.000"
    if abs(x) < 0.0005:
        return _neg(_sig(x, 2))
    return _neg(f"{x:.3f}")


def fauprc(x):
    if x == 0:
        return "0.0000"
    if abs(x) < 0.001:
        return _neg(_sig(x, 2))
    return _neg(f"{x:.4f}")


def f1(x):
    return _neg(f"{x:.1f}")


def f2(x):
    return _neg(f"{x:.2f}")


def fsmall(x):
    """Brier score, calibration-in-the-large: two significant figures."""
    return "0" if x == 0 else _neg(_sig(x, 2))


def fpct(x):
    """Proportion given as a fraction -> percentage with one decimal (no percent sign)."""
    return _neg(f"{100 * x:.1f}")


def fpct3(x_percent):
    """A value already in percent, three significant figures."""
    return _neg(_sig(x_percent, 3))


def fcount(n):
    return f"{int(round(n)):,}".replace(",", "{,}")


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fci(lo, hi, fmt):
    a, b = fmt(lo), fmt(hi)
    return f"{a}--{b}" if lo >= 0 and hi >= 0 and not a.startswith("$-$") else f"{a} to {b}"


def ffull(v, lo, hi, fmt):
    return f"{fmt(v)} (95\\% CI {fci(lo, hi, fmt)})"


METRIC_FMT = {"auroc": f3, "auprc": fauprc, "lift": f1, "p500x": f1, "brier": fsmall}
for _k in KS:
    METRIC_FMT[f"p{_k}"] = f3
    METRIC_FMT[f"r{_k}"] = f3
METRIC_FMT["pct"] = fpct


def mfmt(metric):
    return METRIC_FMT[metric]


_US = [("licence", "license"), ("misdemeanour", "misdemeanor"), ("labelled", "labeled"), ("labelling", "labeling"),
       ("modelling", "modeling"), ("modelled", "modeled"), ("colour", "color"), ("behaviour", "behavior"), ("programme", "program"),
       ("centre", "center"), ("normalis", "normaliz"), ("favour", "favor"), ("analyse", "analyze"), ("organis", "organiz"),
       ("summaris", "summariz"), ("recognis", "recogniz"), ("optimis", "optimiz"), ("categoris", "categoriz"), ("randomis", "randomiz"),
       ("standardis", "standardiz"), ("prioritis", "prioritiz"), ("whilst", "while"), ("judgement", "judgment")]


def us(s):
    """American spelling for generated text (tables, notes, key values, manifests)."""
    s = str(s)
    for uk, am in _US:
        s = s.replace(uk, am).replace(uk.capitalize(), am.capitalize())
    return s


def esc(s):
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def plain(s):
    """LaTeX value string -> plain text for a figure."""
    return (s.replace("{,}", ",").replace("\\%", "%").replace("$-$", "−").replace("$<$", "<")
            .replace("--", "–").replace("\\&", "&"))


def ok(*xs):
    return all(x is not None and not (isinstance(x, float) and math.isnan(x)) for x in xs)


def wilson(k, n, z=1.96):
    if n <= 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ----------------------------------------------------------------------------- loading
def _pick_labels(df, cfg_primary, v2_label, also):
    labels = list(dict.fromkeys(df["root"]))
    v2 = v2_label if v2_label in labels else None
    if cfg_primary:
        prim = [cfg_primary]
    elif "v3" in labels:
        prim = ["v3"]
    else:
        prim = [l for l in labels if l != v2 and l not in also][:1]
    prim += [l for l in also if l in labels and l not in prim]
    return prim, v2


def _norm_metric(m):
    return m.replace("@", "")


def _normalise_paired(df, prim, v2):
    """-> frame with a = first term, b = second term, diff = a - b (CI flipped for reference-minus-model rows)."""
    rows = []
    for r in df.itertuples(index=False):
        kind = r.kind
        if kind == "model_vs_reference":
            a = (r.root_y, r.design_y, r.model_y)
            b = (r.root_x, r.design_x, r.model_x)
            diff, lo, hi = -r.diff_point, -r.ci_hi, -r.ci_lo
        else:
            a = (r.root_x, r.design_x, r.model_x)
            b = (r.root_y, r.design_y, r.model_y)
            diff, lo, hi = r.diff_point, r.ci_lo, r.ci_hi
        rows.append({"kind": kind, "family": r.family, "metric": _norm_metric(r.metric), "root_a": a[0], "design_a": a[1],
                     "model_a": a[2], "root_b": b[0], "design_b": b[1], "model_b": b[2], "diff": diff, "lo": lo,
                     "hi": hi, "p": r.p, "holm": getattr(r, "p_holm", np.nan), "n_boot": r.n_boot})
    out = pd.DataFrame(rows)
    return _retag_confirmatory(out, prim)


def _holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def _retag_confirmatory(df, prim):
    """The shared reanalysis tags confirmatory tests for its FIRST root only (v2 in the v3 run), so the v3 rows came out
    'exploratory' with Holm taken over all rows. Re-apply the protocol rule (amendment 12a, reanalyse_pairs.json) to the
    primary root and recompute Holm within the family and metric: A minus B per model; LightGBM minus each other model in B."""
    if df.empty or not prim:
        return df
    spec = json.loads((CODE / "reanalyse_pairs.json").read_text(encoding="utf-8"))["confirmatory"]
    root = prim[0]
    pr = df.root_a == root
    if (df[pr].family == "confirmatory").any():
        return df
    models = set(spec["models"])
    conf = pr & df.model_a.isin(models) & (
        ((df.kind == "model_vs_reference") & df.design_a.isin(spec["model_vs_reference_designs"]) & (df.design_a == df.design_b))
        | ((df.kind == "design_contrast") & pd.Series([[a, b] in spec["design_contrasts"] for a, b in zip(df.design_a, df.design_b)], index=df.index)
           & (df.model_a == df.model_b)))
    df = df.copy()
    df.loc[conf, "family"] = "confirmatory"
    for _, ix in df[conf].groupby("metric").groups.items():
        df.loc[ix, "holm"] = _holm(df.loc[ix, "p"].values)
    return df


def _rundirs(ds, prim, v2):
    d = DATASETS[ds]
    out = {}
    if prim:
        out[prim[0]] = d["res"]
        for (p, lab) in d["extra_runs"]:
            out[lab] = p
    for l in prim[1:]:
        out.setdefault(l, d["res"])
    if v2:
        out[v2] = V2_RES
    return out


def load_summaries(ds):
    """Dict of everything a script needs for one dataset (cached). Missing inputs are None / empty frames."""
    if ds in _CACHE:
        return _CACHE[ds]
    d = DATASETS[ds]
    sd = d["shared"]
    S = {"ds": ds, "dir": d["res"], "shared_dir": sd}
    summ = _csv(sd / "summary_shared.csv")
    paired = _csv(sd / "paired_shared.csv")
    cal = _csv(sd / "calibration_extras.csv")
    also = [lab for _, lab in d["extra_runs"]]
    S.update(metrics=None, v2=None, paired=None, paired_v2=None, cross=None, cal=None, cal_v2=None, primary=[], v2label=None)
    if summ is None:
        warn(f"[{ds}] {sd / 'summary_shared.csv'} not found: no summary numbers for this dataset")
    else:
        prim, v2 = _pick_labels(summ, CFG["primary_label"] if ds == "partd" else None, CFG["v2_label"] if ds == "partd" else "v2", also)
        S["primary"], S["v2label"] = prim, v2
        order = {l: i for i, l in enumerate(prim)}

        def take(df, labels):
            df = df[df["root"].isin(labels)].copy()
            df["_o"] = df["root"].map({l: i for i, l in enumerate(labels)})
            df = df.sort_values("_o", kind="stable").drop_duplicates(["design", "model"]).drop(columns="_o")
            return df.reset_index(drop=True)

        def prep(df):
            df = df.copy()
            df["prevalence_test"] = df["prevalence_mean"]
            return df

        S["metrics"] = prep(take(summ, prim))
        if v2:
            S["v2"] = prep(take(summ, [v2]))
        if cal is not None:
            S["cal"] = take(cal, prim)
            if v2:
                S["cal_v2"] = take(cal, [v2])
        if paired is not None:
            pn = _normalise_paired(paired, prim, v2)
            same = pn.root_a == pn.root_b
            S["paired"] = pn[same & pn.root_a.isin(prim)].reset_index(drop=True)
            if v2:
                S["paired_v2"] = pn[same & (pn.root_a == v2)].reset_index(drop=True)
                S["cross"] = pn[(pn.kind == "cross_root") & pn.root_a.isin(prim) & (pn.root_b == v2)].reset_index(drop=True)
            else:
                S["cross"] = pn.iloc[0:0]
        else:
            warn(f"[{ds}] {sd / 'paired_shared.csv'} not found: no paired tests")
    S["rundirs"] = _rundirs(ds, S["primary"], S["v2label"])
    S["labels"] = _csv(d["labels"])
    S["designs"] = _csv(d["designs_csv"])
    S["extra"] = {}
    _CACHE[ds] = S
    return S


def extra_csv(ds, name):
    """A csv from the extra-analyses folder (cached); None with a warning when missing."""
    S = load_summaries(ds)
    if name not in S["extra"]:
        p = DATASETS[ds]["extra"] / name
        df = _csv(p)
        if df is None:
            warn(f"[{ds}] {p} not found")
        S["extra"][name] = df
    return S["extra"][name]


def extra_json(ds, name):
    p = DATASETS[ds]["extra"] / name
    if not p.exists():
        warn(f"[{ds}] {p} not found")
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def metric_row(S, design, model, v2=False):
    m = S["v2"] if v2 else S["metrics"]
    if m is None:
        return None
    r = m[(m.design == design) & (m.model == model)]
    return None if r.empty else r.iloc[0]


def cal_row(S, design, model, v2=False):
    m = S["cal_v2"] if v2 else S["cal"]
    if m is None:
        return None
    r = m[(m.design == design) & (m.model == model)]
    return None if r.empty else r.iloc[0]


def value_ci(row, metric):
    """(value, lo, hi) for a short metric name from a summary_shared row. 'p500x' = P@500 / prevalence."""
    if row is None:
        return np.nan, np.nan, np.nan
    prev = row["prevalence_mean"]
    if metric == "p500x":
        return row["p@500_mean"] / prev, row["p@500_ci_lo"] / prev, row["p@500_ci_hi"] / prev
    c = {"p100": "p@100", "p500": "p@500", "p1000": "p@1000", "r100": "r@100", "r500": "r@500", "r1000": "r@1000"}.get(metric, metric)
    return row.get(f"{c}_mean", np.nan), row.get(f"{c}_ci_lo", np.nan), row.get(f"{c}_ci_hi", np.nan)


def paired_row(S, a, b, metric, v2=False):
    """Row of the normalised paired table for (design, model) a minus b, or None. a, b are (design, model)."""
    pr = S["paired_v2"] if v2 else S["paired"]
    if pr is None or pr.empty:
        return None
    r = pr[(pr.design_a == a[0]) & (pr.model_a == a[1]) & (pr.design_b == b[0]) & (pr.model_b == b[1]) & (pr.metric == metric)]
    return None if r.empty else r.iloc[0]


def run_jsons(S, design, model, v2=False):
    """All seeds' metrics.json (dicts) for a (design, model) of the primary (or v2) root; [] if none."""
    row = metric_row(S, design, model, v2)
    if row is None:
        return []
    base = S["rundirs"].get(row["root"])
    if base is None:
        return []
    key = (str(base), design, model)
    if key not in _CACHE:
        _CACHE[key] = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(base).glob(f"{design}__{model}__seed*/metrics.json"))]
    return _CACHE[key]


def run_stats(S, design, model, v2=False):
    js = run_jsons(S, design, model, v2)
    if not js:
        return None
    mean = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")
    vauc = [j["val_auroc"] if "val_auroc" in j else j.get("extra", {}).get("val_es_score") for j in js]
    vauc = [x for x in vauc if x is not None]
    return {"n_seeds": len(js), "val_auprc": mean([j["val_auprc"] for j in js]), "val_auroc": mean(vauc),
            "n_params": js[0].get("n_params"), "train_seconds": mean([j["timing"]["train_seconds"] for j in js]),
            "predict_ms": mean([j["timing"]["predict_ms_per_1000_rows"] for j in js]), "j0": js[0], "all": js}


def run_files(S, design, model, name="preds.npz", v2=False):
    row = metric_row(S, design, model, v2)
    if row is None:
        return []
    base = S["rundirs"].get(row["root"])
    return sorted(Path(base).glob(f"{design}__{model}__seed*/{name}")) if base is not None else []


def have(S, design, model, v2=False):
    return metric_row(S, design, model, v2) is not None


def designs_in(S):
    m = S["metrics"]
    return [] if m is None else [d for d in ALL_DESIGNS if (m.design == d).any()]


def models_in(S, d, pool=None):
    return [m for m in (pool or MODELS) if have(S, d, m)]
