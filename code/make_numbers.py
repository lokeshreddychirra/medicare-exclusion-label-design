"""Write manuscript/numbers.tex (LaTeX macros), numbers_keys.md and missing_keys.txt from the saved results.

  python make_numbers.py [--root DIR] [--partb-root DIR] [--shared-dir DIR] [--extra-dir DIR] ...   (see resultsio.py)

Every number in the manuscript comes from here: \\num{key} expands to a formatted value.
Confidence intervals and paired tests are read only from <root>/shared/*.csv (shared-weight bootstrap).
Keys whose source does not exist (a design or model not run yet, Part B before it runs) are skipped with a warning;
\\num then prints the visible [key?] marker. Extra keys wanted by the writer are listed in manuscript/needed_keys.txt;
keys that main.tex or supplement.tex use but that were not produced are written to manuscript/missing_keys.txt.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resultsio as rio
from resultsio import (ALL_DESIGNS, BASELINES, DEEP, DESIGN_LABEL, FAMILIES, GROUPINGS, KS, MANDIR, MODEL_LABEL, MODELS, f1,
                       f2, f3, fauprc, fcount, fci, ffull, fp, fpct, fpct3, fsmall, load_summaries, metric_row, cal_row, mfmt,
                       ok, run_jsons, run_stats, value_ci, warn)

MAIN_METRICS = ["auroc", "auprc", "lift"] + [f"p{k}" for k in KS] + [f"r{k}" for k in KS]
PAIR_FMT = {"auroc": f3, "auprc": fauprc, "lift": f1, **{f"{a}{k}": f3 for a in "pr" for k in KS}}
HEADER = (r"\makeatletter\newcommand{\num}[1]{\@ifundefined{num@#1}{\textbf{[\detokenize{#1}?]}}{\csname num@#1\endcsname}}"
          r"\makeatother")
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


class Keys(dict):
    def put(self, key, val):
        self[key] = val

    def val(self, key, v, fmt):
        """Write fmt(v) unless v is missing."""
        if ok(v):
            self[key] = fmt(v)

    def stat(self, key, v, lo, hi, fmt, p=None, holm=None, with_ci=True):
        """value, .lo, .hi, .ci, .full (and .p, .holm)."""
        if not ok(v):
            return
        self[key] = fmt(v)
        if with_ci and ok(lo, hi):
            self[key + ".lo"], self[key + ".hi"] = fmt(lo), fmt(hi)
            self[key + ".ci"] = fci(lo, hi, fmt)
            self[key + ".full"] = ffull(v, lo, hi, fmt)
        if p is not None and ok(p):
            self[key + ".p"] = fp(p)
        if holm is not None and ok(holm):
            self[key + ".holm"] = fp(holm)


def pct_stat(K, key, v, lo, hi):
    """Proportion -> percentage keys (.pct without sign, .pct.full with sign and CI)."""
    K.stat(key + ".pct", v, lo, hi, fpct)
    if ok(v, lo, hi):
        K[key + ".pct.full"] = f"{fpct(v)}\\% (95\\% CI {fci(100 * lo, 100 * hi, lambda x: f'{x:.1f}')}\\%)"


def prefix(ds, v2):
    return f"v2.{ds}" if v2 else ds


def ymd(s):
    y, m, d = (int(x) for x in str(s).split("-"))
    return f"{d} {MONTHS[m - 1]} {y}"


# ----------------------------------------------------------------------------- main metrics
def main_keys(K, ds, S, v2=False):
    m = S["v2"] if v2 else S["metrics"]
    if m is None:
        return
    p0 = prefix(ds, v2)
    for _, r in m.iterrows():
        d, mod = r["design"], r["model"]
        pre = f"{p0}.{d}.{mod}"
        for met in MAIN_METRICS + ["p500x"]:
            v, lo, hi = value_ci(r, met)
            K.stat(f"{pre}.{met}", v, lo, hi, mfmt(met))
            if met == "p500x":
                K.stat(f"{pre}.p500_lift", v, lo, hi, mfmt(met))
        for met in [f"p{k}" for k in KS] + [f"r{k}" for k in KS]:
            v, lo, hi = value_ci(r, met)
            pct_stat(K, f"{pre}.{met}", v, lo, hi)
        K.put(f"{pre}.auroc.sd", f3(r["auroc_sd"]))
        K.put(f"{pre}.auprc.sd", fauprc(r["auprc_sd"]))
        K.put(f"{pre}.nseeds", str(int(r["n_seeds"])))
        K.put(f"{pre}.n", fcount(r["n_test"]))
        K.put(f"{pre}.npos", fcount(r["n_pos_test"]))
        K.put(f"{pre}.prev", fpct3(100 * r["prevalence_mean"]))
        st = run_stats(S, d, mod, v2)
        if st:
            K.put(f"{pre}.valauprc", fauprc(st["val_auprc"]))
            if ok(st["val_auroc"]):
                K.put(f"{pre}.valauroc", f3(st["val_auroc"]))
            K.put(f"{pre}.params", fcount(st["n_params"]))
            K.put(f"{pre}.trainsec", f"{st['train_seconds']:.0f}")
            K.put(f"{pre}.predms", f"{st['predict_ms']:.1f}")
    if v2:
        return
    for d in ALL_DESIGNS:
        sub = m[(m.design == d) & m.model.isin(MODELS)]
        if sub.empty:
            continue
        for met, col in [("auroc", "auroc_mean"), ("auprc", "auprc_mean"), ("lift", "lift_mean"), ("p500", "p@500_mean"),
                         ("r1000", "r@1000_mean")]:
            b = sub.loc[sub[col].idxmax()]
            K.put(f"{ds}.best.{d}.{met}.model", MODEL_LABEL[b.model])
            K.put(f"{ds}.best.{d}.{met}.key", b.model)
        deep = sub[sub.model.isin(DEEP)]
        if len(deep):
            b = deep.loc[deep["auprc_mean"].idxmax()]
            K.put(f"{ds}.bestdeep.{d}.model", MODEL_LABEL[b.model])
            K.put(f"{ds}.bestdeep.{d}.key", b.model)
    # best time-correct model: highest AUPRC among the six main models in designs B and Btraj
    sub = m[m.design.isin(["B", "Btraj"]) & m.model.isin(MODELS)]
    if len(sub):
        b = sub.loc[sub["auprc_mean"].idxmax()]
        pre = f"{ds}.besttc"
        K.put(f"{pre}.model", MODEL_LABEL[b.model])
        K.put(f"{pre}.key", b.model)
        K.put(f"{pre}.design", b.design)
        K.put(f"{pre}.designlabel", DESIGN_LABEL[b.design].lower())
        for met in ("auroc", "auprc", "lift", "p500x"):
            v, lo, hi = value_ci(b, met)
            K.stat(f"{pre}.{met}", v, lo, hi, mfmt(met))
        for met in ("p500", "r500", "r1000"):
            v, lo, hi = value_ci(b, met)
            pct_stat(K, f"{pre}.{met}", v, lo, hi)
    # ratio of LightGBM point values between label designs (prior-work design over time-correct design, etc.)
    for da, db in [("Afau", "B"), ("Agrp", "B"), ("A", "B"), ("Brel", "B"), ("Btraj", "B")]:
        ra, rb = metric_row(S, da, "lightgbm"), metric_row(S, db, "lightgbm")
        if ra is None or rb is None:
            continue
        for met, nd in (("auprc", 1), ("lift", 1), ("auroc", 2)):
            va, vb = value_ci(ra, met)[0], value_ci(rb, met)[0]
            if ok(va, vb) and vb > 0:
                K.put(f"{ds}.ratio.{da}_vs_{db}.{met}", f"{va / vb:.{nd}f}")
    for d in ALL_DESIGNS:
        K.put(f"name.design.{d}", DESIGN_LABEL[d])
    for mod, lab in MODEL_LABEL.items():
        K.put(f"name.model.{mod}", lab)


# ----------------------------------------------------------------------------- paired tests
def _pair_key(r, p0):
    return f"{p0}.paired.{r.design_a}.{r.model_a}_vs_{r.design_b}_{r.model_b}"


def paired_keys(K, ds, S, v2=False):
    pr = S["paired_v2"] if v2 else S["paired"]
    if pr is None or pr.empty:
        return
    p0 = prefix(ds, v2)
    for r in pr.itertuples():
        if r.metric not in PAIR_FMT:
            continue
        pre = f"{_pair_key(r, p0)}.{r.metric}"
        K.stat(pre, r.diff, r.lo, r.hi, PAIR_FMT[r.metric], p=r.p, holm=r.holm)
        K.put(pre + ".fam", r.family)
        if r.metric[0] in "pr":
            K.stat(pre + ".pct", 100 * r.diff, 100 * r.lo, 100 * r.hi, lambda x: f"{x:.1f}".replace("-", "$-$"))
    # design contrast of the same model: A minus B ("inflation") and its companions
    for r in pr[(pr.kind == "design_contrast") & (pr.design_a == "A") & (pr.design_b == "B") & (pr.model_a == pr.model_b)].itertuples():
        if r.metric not in PAIR_FMT:
            continue
        pre = f"{p0}.infl.{r.model_a}.{r.metric}"
        K.stat(pre, r.diff, r.lo, r.hi, PAIR_FMT[r.metric], p=r.p, holm=r.holm)
        ra, rb = metric_row(S, "A", r.model_a, v2), metric_row(S, "B", r.model_a, v2)
        va, vb = value_ci(ra, r.metric)[0], value_ci(rb, r.metric)[0]
        if ok(va, vb):
            K.put(pre + ".A", PAIR_FMT[r.metric](va))
            K.put(pre + ".B", PAIR_FMT[r.metric](vb))
            if vb > 0:
                K.put(pre + ".ratio", f"{va / vb:.2f}")


def cross_keys(K, ds, S):
    """v3 minus v2 for the same design and model (shared weights, so the pairing is real)."""
    cr = S["cross"]
    if cr is None or cr.empty:
        return
    for r in cr.itertuples():
        if r.metric in PAIR_FMT:
            K.stat(f"{ds}.crossroot.{r.design_a}.{r.model_a}.{r.metric}", r.diff, r.lo, r.hi, PAIR_FMT[r.metric], p=r.p)


# ----------------------------------------------------------------------------- calibration
def cal_keys(K, ds, S, v2=False):
    c = S["cal_v2"] if v2 else S["cal"]
    if c is None or c.empty:
        return
    p0 = prefix(ds, v2)
    pct1 = lambda x: f"{100 * x:.1f}"
    spec = [("citl", "citl_diff", fsmall), ("citlratio", "citl_ratio", f2), ("slope", "cal_slope", f2),
            ("intercept", "cal_intercept", f2), ("bss", "bss", fsmall), ("brier", "brier", fsmall), ("brierconst", "brier_const", fsmall),
            ("top500obs", "top500_obs", pct1), ("top500pred", "top500_pred", pct1),
            ("top01obs", "top0.1pct_obs", pct1), ("top01pred", "top0.1pct_pred", pct1)]
    for _, r in c.iterrows():
        pre = f"{p0}.{r['design']}.{r['model']}"
        for name, col, fmt in spec:
            v = r[f"{col}_mean"]
            lo, hi = r.get(f"{col}_ci_lo", np.nan), r.get(f"{col}_ci_hi", np.nan)
            sc = 100 if fmt is pct1 else 1
            K.stat(f"{pre}.{name}", v, lo, hi, fmt)
            if not ok(lo, hi):
                K.pop(f"{pre}.{name}.ci", None)
        K.put(f"{pre}.cal.nseeds", str(int(r["n_seeds"])))


# ----------------------------------------------------------------------------- families, time to exclusion
def tte_keys(K, ds, S):
    t = rio.extra_csv(ds, "time_to_exclusion.csv")
    if t is None:
        return
    sub_key = {"all_positives": "all", "excl_2023": "y2023", "excl_2024": "y2024", "family_fraud": "fraud", "family_cs": "cs",
               "family_lic": "lic", "family_other": "other"}
    for _, r in t.iterrows():
        if r["subgroup"] not in sub_key or r["model"].startswith("nnpu_pi"):
            continue
        k = sub_key[r["subgroup"]]
        fam = r["subgroup"].startswith("family_")
        d, mod = r["design"], r["model"]
        K.put(f"{ds}.fam.{d}.{k}.npos" if fam else f"{ds}.tte.{d}.{k}.npos", fcount(r["n_pos"]))
        if not ok(r["auroc_mean"]):
            continue
        pre = f"{ds}.fam.{d}.{mod}.{k}" if fam else f"{ds}.tte.{d}.{mod}.{k}"
        K.put(f"{pre}.auroc", f3(r["auroc_mean"]))
        K.put(f"{pre}.auroc.sd", f3(r["auroc_sd"]))
        K.put(f"{pre}.auprc", fauprc(r["auprc_mean"]))
        if ok(r["auprc_chance"]) and r["auprc_chance"] > 0:
            K.put(f"{pre}.lift", f1(r["auprc_mean"] / r["auprc_chance"]))
        for name, col in [("r500", "r@500_mean"), ("r1000", "r@1000_mean"), ("rfull500", "rfull@500_mean"),
                          ("rfull1000", "rfull@1000_mean")]:
            if col in r and ok(r[col]):
                K.put(f"{pre}.{name}", f3(r[col]))
                K.put(f"{pre}.{name}.pct", fpct(r[col]))
                sdc = col.replace("_mean", "_sd")
                if sdc in r and ok(r[sdc]):
                    K.put(f"{pre}.{name}.sd", f3(r[sdc]))
        if r["subgroup"] in ("excl_2023", "excl_2024"):
            K.put(f"{ds}.tte.{d}.{k}.share", fpct(r["share_of_positives"]))


def types_keys(K, ds, S):
    e = rio.extra_csv(ds, "exclusion_types.csv")
    if e is not None:
        for r in e.itertuples():
            if r.type == "TOTAL_POSITIVES":
                for nm, col in [("A", "n_A_test"), ("Btrain", "n_B_train"), ("Bval", "n_B_val"), ("Btest", "n_B_test")]:
                    v = getattr(r, col)
                    if ok(v):
                        K.put(f"{ds}.types.total.{nm}", fcount(v))
                continue
            pre = f"{ds}.types.{r.type}"
            K.put(f"{pre}.family", str(r.paper_family))
            K.put(f"{pre}.mandatory", str(r.mandatory))
            for nm, col in [("A", "n_A_test"), ("Btrain", "n_B_train"), ("Bval", "n_B_val"), ("Btest", "n_B_test")]:
                v = getattr(r, col)
                if ok(v):
                    K.put(f"{pre}.{nm}", fcount(v))
        n_types = int(((e.type != "TOTAL_POSITIVES") & (e.n_B_test.fillna(0) > 0)).sum())
        K.put(f"{ds}.types.n_with_positives_Btest", str(n_types))
    g = rio.extra_csv(ds, "family_groupings_results.csv")
    if g is not None:
        short = {"paper": {"fraud": "fraud"}, "mandatory_vs_permissive": {"mandatory_1128a": "fraud"}, "alt_fraud": {"alt_fraud": "fraud"}}
        for r in g.itertuples():
            pre = f"{ds}.groupings.{r.design}.{r.grouping}.{r.family}"
            if ok(r.n_pos):
                K.put(f"{pre}.npos", fcount(r.n_pos))
            K.put(f"{pre}.share", fpct(r.share_of_positives))
            if ok(r.auroc_mean):
                K.put(f"{pre}.auroc", f3(r.auroc_mean))
                K.put(f"{pre}.auroc.sd", f3(r.auroc_sd))
                K.put(f"{pre}.auprc", fauprc(r.auprc_mean))
            if r.family in short.get(r.grouping, {}):
                nm = {"paper": "paper", "mandatory_vs_permissive": "mandatory", "alt_fraud": "altfraud"}[r.grouping]
                K.put(f"{ds}.fraudshare.{r.design}.{nm}", fpct(r.share_of_positives))
                if ok(r.n_pos):
                    K.put(f"{ds}.fraudshare.{r.design}.{nm}.n", fcount(r.n_pos))


# ----------------------------------------------------------------------------- NPI coverage and linkage
def npi_keys(K, ds, S):
    c = rio.extra_csv(ds, "npi_coverage.csv")
    if c is not None:
        for r in c.itertuples():
            if r.breakdown == "overall":
                tag = "all" if r.key == "all years" else "window"
            elif r.breakdown == "year":
                tag = f"y{int(float(r.key))}" if str(r.key).replace(".0", "").isdigit() else f"y{r.key}"
            else:
                tag = f"type.{r.key}"
            pre = f"{ds}.npi.{tag}"
            K.val(f"{pre}.rows", r.n_rows, fcount)
            K.val(f"{pre}.with", r.n_with_npi, fcount)
            K.val(f"{pre}.without", r.n_without_npi, fcount)
            K.val(f"{pre}.share", r.share_with_npi, fpct)
            K.val(f"{pre}.ind_rows", r.n_individual_rows, fcount)
            K.val(f"{pre}.ind_with", r.n_individual_with_npi, fcount)
            K.val(f"{pre}.ind_share", r.share_individual_with_npi, fpct)
    j = rio.extra_json(ds, "npi_linkage.json")
    if j is not None:
        K.put(f"{ds}.link.window", str(j.get("leie_window", "")).replace("-", "--"))
        K.put(f"{ds}.link.partd_individuals", fcount(j["n_partd_individual_prescribers"]))
        for blk, tag in [("rows_without_npi", "wo"), ("rows_with_npi", "wi")]:
            for k, v in j.get(blk, {}).items():
                if isinstance(v, dict):
                    for k2, v2 in v.items():
                        if v2 is not None:
                            K.put(f"{ds}.link.{tag}.{k}.{k2}", fcount(v2))
                elif v is not None:
                    K.put(f"{ds}.link.{tag}.{k}", fpct(v) if k.startswith("share") else fcount(v))


# ----------------------------------------------------------------------------- fairness
def fair_keys(K, ds, S, k=500):
    fr = None
    p = S["dir"] / "summary_fairness.csv"
    if p.exists():
        fr = pd.read_csv(p)
    if fr is not None and not fr.empty:
        fr = fr[fr.k == k]
        grp = {"rural": ("rural", "Rural (RUCA 4-10)"), "minority_q4": ("minority", "Q4 (highest)")}
        for (d, mod), g in fr.groupby(["design", "model"]):
            pres = [f"{ds}.fair.{d}.{mod}"] + ([f"{ds}.fair"] if (d, mod) == ("Btraj", "lightgbm") else [])
            for pre in pres:
                for gv in ("rural", "minority", "type", "state"):
                    s_ = g[g.group_var == gv]
                    if s_.empty:
                        continue
                    K.put(f"{pre}.{gv}.tvd", f3(s_.tvd_mean.iloc[0]))
                    ok_ = s_[~s_.suppressed_lt11 & (s_.share_base > 0)]
                    if gv in ("type", "state") and len(ok_):
                        K.put(f"{pre}.{gv}.max_ratio", f1(ok_.ratio.max()))
                for name, (gv, label) in grp.items():
                    c = g[(g.group_var == gv) & (g.group == label)]
                    if len(c) and not c.suppressed_lt11.iloc[0]:
                        K.put(f"{pre}.{name}.topk_share", f1(100 * c.share_topk.iloc[0]))
                        K.put(f"{pre}.{name}.base_share", f1(100 * c.share_base.iloc[0]))
                        K.put(f"{pre}.{name}.ratio", f"{c.ratio.iloc[0]:.2f}")
    h = rio.extra_csv(ds, "fairness_high_ratio.csv")
    if h is not None:
        for (d, mod, gv), g in h[h.k == k].groupby(["design", "model", "group_var"], sort=False):
            g = g.sort_values("ratio", ascending=False)
            K.put(f"{ds}.fair.hr.{d}.{mod}.{gv}.n", str(len(g)))
            for i, r in enumerate(g.itertuples(), 1):
                pre = f"{ds}.fair.hr.{d}.{mod}.{gv}.{i}"
                K.put(f"{pre}.group", rio.esc(r.group))
                K.put(f"{pre}.ratio", f1(r.ratio))
                K.put(f"{pre}.nflag", f"{r.n_flag:.0f}")
                K.put(f"{pre}.nbase", fcount(r.n_base))
                if ok(r.precision):
                    K.put(f"{pre}.precision", fpct(r.precision))
                    if ok(r.precision_ci_lo, r.precision_ci_hi):
                        K.put(f"{pre}.precision.ci", fci(100 * r.precision_ci_lo, 100 * r.precision_ci_hi, lambda x: f"{x:.1f}"))
                if ok(r.recall):
                    K.put(f"{pre}.recall", fpct(r.recall))
            if len(g):
                K.put(f"{ds}.fair.hr.{d}.{mod}.{gv}.overall_precision", fpct(g.overall_precision.iloc[0]))
                K.put(f"{ds}.fair.hr.{d}.{mod}.{gv}.overall_recall", fpct(g.overall_recall.iloc[0]))
    g = rio.extra_csv(ds, "fairness_groupwise.csv")
    if g is not None:
        g = g[(g.seed.astype(str) == "mean") & (g.k == k)]
        for (d, mod, gv), s_ in g.groupby(["design", "model", "group_var"]):
            if mod not in ("lightgbm", "base_drop"):
                continue
            ok_ = s_[~s_.suppressed.astype(bool)]
            K.put(f"{ds}.fair.gw.{d}.{mod}.{gv}.ngroups", str(len(s_)))
            K.put(f"{ds}.fair.gw.{d}.{mod}.{gv}.ngroups_shown", str(len(ok_)))
            if len(ok_):
                K.put(f"{ds}.fair.gw.{d}.{mod}.{gv}.max_ratio", f1(ok_.ratio.max()))


# ----------------------------------------------------------------------------- sensitivity (validation positives removed)
def sens_keys(K, ds, S):
    """Point estimates only: the shared bootstrap does not include this analysis, so no CI is written."""
    m = S["metrics"]
    if m is None:
        return
    for _, r in m.iterrows():
        d, mod = r["design"], r["model"]
        js = [j for j in run_jsons(S, d, mod) if "sensitivity_excl_val_positives" in j]
        if not js:
            continue
        pre = f"{ds}.sens.{d}.{mod}"
        for met, f in [("auroc", f3), ("auprc", fauprc), ("p@500", f3), ("r@500", f3)]:
            vals = [j["sensitivity_excl_val_positives"]["metrics"][met]["value"] for j in js]
            name = met.replace("@", "")
            K.put(f"{pre}.{name}", f(float(np.mean(vals))))
            K.put(f"{pre}.{name}.sd", f(float(np.std(vals, ddof=1))) if len(vals) > 1 else "0")
        prev = js[0]["sensitivity_excl_val_positives"]["prevalence"]
        K.put(f"{pre}.lift", f1(float(np.mean([j["sensitivity_excl_val_positives"]["metrics"]["auprc"]["value"] for j in js])) / prev))
        s0 = js[0]["sensitivity_excl_val_positives"]
        K.put(f"{ds}.sens.{d}.n", fcount(s0["n_test"]))
        K.put(f"{ds}.sens.{d}.npos", fcount(s0["n_pos"]))
        K.put(f"{ds}.sens.{d}.nexcl", fcount(s0["n_excluded"]))
        K.put(f"{ds}.sens.{d}.nposexcl", fcount(s0["n_pos_excluded"]))
        K.put(f"{ds}.sens.{d}.prev", fpct3(100 * prev))


# ----------------------------------------------------------------------------- tuning
def tune_keys(K):
    tdir = rio.CFG["tuning"]
    files = sorted(Path(tdir).glob("*__t*.json")) if Path(tdir).exists() else []
    if not files:
        warn(f"no tuning trials in {tdir}")
        return
    trials = {}
    for p in files:
        j = json.loads(p.read_text(encoding="utf-8"))
        trials.setdefault(j["family"], []).append(j)
    cfgp = rio.CODE / "config_v3.json"
    chosen_cfg = {}
    if cfgp.exists():
        t = json.loads(cfgp.read_text(encoding="utf-8")).get("tuning", {})
        chosen_cfg = t.get("chosen", {})
        K.put("tune.complete", "yes")
        K.put("tune.design", str(t.get("design", "B")))
        K.put("tune.fitseed", str(t.get("fit_seed", 0)))
    sp = rio.CODE / "tune_space.json"
    if sp.exists():
        s = json.loads(sp.read_text(encoding="utf-8"))
        K.put("tune.ntrials", str(s["n_trials"]))
        K.put("tune.rngseed", str(s["rng_seed"]))
    for fam, ts in trials.items():
        ts = sorted(ts, key=lambda j: int(j["trial"].split("__t")[1]))
        best = max(ts, key=lambda j: j["val_auroc"])
        if fam in chosen_cfg:
            best = next((j for j in ts if j["trial"] == chosen_cfg[fam]["trial"]), best)
        pre = f"tune.{fam}"
        K.put(f"{pre}.trials", str(len(ts)))
        K.put(f"{pre}.chosen.trial", best["trial"].split("__t")[1])
        K.put(f"{pre}.chosen.valauroc", f3(best["val_auroc"]))
        K.put(f"{pre}.chosen.valauprc", fauprc(best["val_auprc"]))
        K.put(f"{pre}.default.valauroc", f3(ts[0]["val_auroc"]))
        K.put(f"{pre}.valauroc.min", f3(min(j["val_auroc"] for j in ts)))
        K.put(f"{pre}.valauroc.max", f3(max(j["val_auroc"] for j in ts)))
        K.put(f"{pre}.gain", f3(best["val_auroc"] - ts[0]["val_auroc"]))
        K.put(f"{pre}.chosen.is_default", "yes" if best["trial"].endswith("__t0") else "no")
        for k, v in best["params"].items():
            K.put(f"{pre}.chosen.{k}", rio.esc("-".join(str(x) for x in v) if isinstance(v, list) else str(v)))
        K.put(f"{pre}.valset", str(best.get("val_set", "")))
        for j in ts:
            K.put(f"{pre}.t{j['trial'].split('__t')[1]}.valauroc", f3(j["val_auroc"]))


# ----------------------------------------------------------------------------- cohort and design records
def design_info_keys(K, ds, S):
    m = S["metrics"]
    if m is None:
        return
    for d in ALL_DESIGNS:
        rows = m[m.design == d]
        if rows.empty:
            continue
        js = []
        for mod in rows.model:
            js = run_jsons(S, d, mod)
            if js:
                break
        if not js:
            continue
        j = js[0]
        pr = f"{ds}.data.{d}"
        K.put(f"{pr}.train.n", fcount(j["n_train"]))
        K.put(f"{pr}.train.pos", fcount(j["n_train_pos"]))
        K.put(f"{pr}.test.n", fcount(j["n_test"]))
        K.put(f"{pr}.test.pos", fcount(j["n_pos"]))
        K.put(f"{pr}.test.prev", fpct3(100 * j["prevalence"]))
        K.put(f"{pr}.test.prev.pct", fpct3(100 * j["prevalence"]) + "\\%")
        if d == "A" and "val_positives" in j.get("extra", {}):
            K.put(f"{pr}.val.pos", fcount(j["extra"]["val_positives"]))
        di = j.get("design_info", {})
        if "val_positives_after" in di:
            K.put(f"{pr}.val.pos", fcount(di["val_positives_after"]))
            K.put(f"{pr}.val.removed", fcount(di["val_removed_rows_entity_overlap"]))
            K.put(f"{pr}.sens.excluded", fcount(di["test_rows_excluded_in_sensitivity"]))
        for k, v in di.items():
            if k == "release_dates":
                for y, dt in v.items():
                    K.put(f"{pr}.release.y{y}", ymd(dt))
            elif isinstance(v, bool):
                K.put(f"{pr}.info.{k}", "yes" if v else "no")
            elif isinstance(v, (int, float)):
                K.put(f"{pr}.info.{k}", fcount(v) if isinstance(v, int) else f"{v:g}")
            elif isinstance(v, str) and len(v) < 40:
                K.put(f"{pr}.info.{k}", rio.esc(v))
            elif isinstance(v, list) and k == "dropped_columns":
                K.put(f"{pr}.info.n_dropped_columns", str(len(v)))
            elif isinstance(v, list) and k == "types":
                K.put(f"{pr}.info.n_types", str(len(v)))


def data_keys(K, ds, S):
    lab = S["labels"]
    pre = f"{ds}.data"
    if lab is not None:
        for _, r in lab.iterrows():
            y = int(r["year"])
            K.put(f"{pre}.y{y}.rows", fcount(r["n_rows"]))
            K.put(f"{pre}.y{y}.ever", fcount(r["n_ever_in_leie"]))
            K.put(f"{pre}.y{y}.dropped", fcount(r["n_dropped_prior_excl"]))
            K.put(f"{pre}.prior_excl.y{y}", fcount(r["n_dropped_prior_excl"]))
            K.put(f"{pre}.y{y}.pos", fcount(r["n_positive_future"]))
            K.put(f"{pre}.y{y}.prev", fpct3(100 * r["prevalence_future"]))
            for f in FAMILIES:
                K.put(f"{pre}.y{y}.pos.{f}", fcount(r[f"fut_{f}"]))
                K.put(f"{pre}.y{y}.ever.{f}", fcount(r[f"ever_{f}"]))
                if r["n_positive_future"]:
                    K.put(f"{pre}.y{y}.pos.{f}.pct", f"{100 * r[f'fut_{f}'] / r['n_positive_future']:.1f}")
        L = lab.set_index("year")
        if {2019, 2020, 2021, 2022} <= set(L.index):
            K.put(f"{pre}.years", "2019--2022")
            K.put(f"{pre}.years.n", str(len(L)))
            K.put(f"{pre}.rows.total", fcount(L["n_rows"].sum()))
            K.put(f"{pre}.pos.total", fcount(L["n_positive_future"].sum()))
            K.put(f"{pre}.rows.min", fcount(L["n_rows"].min()))
            K.put(f"{pre}.rows.max", fcount(L["n_rows"].max()))
            K.put(f"{pre}.train.rows", fcount(L.loc[[2019, 2020], "n_rows"].sum() - L.loc[[2019, 2020], "n_dropped_prior_excl"].sum()))
            K.put(f"{pre}.train.pos", fcount(L.loc[[2019, 2020], "n_positive_future"].sum()))
            K.put(f"{pre}.val.pos.raw", fcount(L.loc[2021, "n_positive_future"]))
            test_n = L.loc[2022, "n_rows"] - L.loc[2022, "n_dropped_prior_excl"]
            K.put(f"{pre}.test.n", fcount(test_n))
            K.put(f"{pre}.test.pos", fcount(L.loc[2022, "n_positive_future"]))
            K.put(f"{pre}.test.prev", fpct3(100 * L.loc[2022, "n_positive_future"] / test_n))
            K.put(f"{pre}.test.prev.pct", fpct3(100 * L.loc[2022, "n_positive_future"] / test_n) + "\\%")
            for f in FAMILIES:
                K.put(f"{pre}.test.pos.{f}", fcount(L.loc[2022, f"fut_{f}"]))
            K.put(f"{pre}.ever.total", fcount(L["n_ever_in_leie"].sum()))
    des = S["designs"]
    if des is not None and len(des):
        r = des.iloc[0]
        K.put(f"{pre}.train.npos", fcount(r["train_unique_positive_npis"]))
        K.put(f"{pre}.val.pos", fcount(r["val_positives_after_disjoint"]))
        K.put(f"{pre}.val.pos.raw", fcount(r["val_positives"]))
        K.put(f"{pre}.val.overlap", fcount(r["val_positives_overlapping_train"]))
        K.put(f"{pre}.val.removed", fcount(r["val_rows_removed_entity_disjoint"]))
        K.put(f"{pre}.test.overlap.train", fcount(r["test_positives_overlapping_train"]))
        K.put(f"{pre}.test.overlap.val", fcount(r["test_positives_overlapping_val"]))
        K.put(f"{pre}.test.pos_overlap_train", fcount(r["test_positives_overlapping_train"]))
        K.put(f"{pre}.test.pos_overlap_val", fcount(r["test_positives_overlapping_val"]))
        K.put(f"{pre}.train.unique_pos", fcount(r["train_unique_positive_npis"]))
        K.put(f"{pre}.val.pos_raw", fcount(r["val_positives"]))
        K.put(f"{pre}.val.pos_overlap", fcount(r["val_positives_overlapping_train"]))
    design_info_keys(K, ds, S)
    # sensitivity-set sizes for design B come from the run records
    if ds == "partd":
        js = [j for mod in MODELS for j in run_jsons(S, "B", mod)[:1] if "sensitivity_excl_val_positives" in j]
        if js:
            s0 = js[0]["sensitivity_excl_val_positives"]
            K.put(f"{pre}.test.n_sens", fcount(s0["n_test"]))
            K.put(f"{pre}.test.pos_sens", fcount(s0["n_pos"]))
    fs = rio.DATASETS[ds]["proc"] / "feature_spec.json"
    if fs.exists():
        sp = json.loads(fs.read_text(encoding="utf-8"))
        n_num, n_z, n_ind, n_cat = len(sp["num"]), len(sp["z"]), len(sp["ind"]), len(sp["cat"])
        K.put(f"{pre}.features.n", str(n_num + n_z + n_ind + n_cat))
        K.put(f"{pre}.features.num", str(n_num))
        K.put(f"{pre}.features.z", str(n_z))
        K.put(f"{pre}.features.ind", str(n_ind))
        K.put(f"{pre}.features.cat", str(n_cat))
        ts = rio.DATASETS[ds]["proc"] / "traj_spec.json"
        if ts.exists():
            nt = len(json.loads(ts.read_text(encoding="utf-8")))
            K.put(f"{pre}.features.traj", str(nt))
            K.put(f"{pre}.features.n.traj", str(n_num + n_z + n_ind + n_cat + nt))
    nb = S["dir"] / "nnpu_backbone.json"
    if nb.exists():
        K.put(f"{ds}.nnpu.backbone", MODEL_LABEL[json.loads(nb.read_text(encoding="utf-8"))["backbone"]])
    if ds == "partd":
        leie = rio.ROOT / "data" / "leie" / "UPDATED.csv"
        if leie.exists():
            d = pd.read_csv(leie, dtype=str, usecols=["NPI"])
            npi = d["NPI"].fillna("0").str.strip().str.strip("0")
            K.put(f"{pre}.leie.rows", fcount(len(d)))
            K.put(f"{pre}.leie.npi", fcount((npi != "").sum()))
            K.put(f"{pre}.leie.npi_rows", fcount((npi != "").sum()))
            K.put(f"{pre}.leie.snapshot", "17 November 2026")


KEY_DOC = """\
# numbers.tex keys

Generated by code/make_numbers.py. Values are LaTeX source. `\\num{key}` prints `[key?]` in bold when a key is missing.
All intervals and paired tests come from the shared-weight bootstrap files `<root>/shared/*.csv` (one Poisson(1) weight
per test row, common to all seeds, models and designs). `<ds>` is `partd` (Part D) or `partb` (Part B).

Value conventions: `.ci` joins bounds with `--` (` to ` when a bound is negative); `.lo`, `.hi` are the bounds;
`.full` is `value (95\\% CI lo--hi)`; `.p` is a two-sided bootstrap p value (`$<$0.001` below 0.001); `.holm` the
Holm-adjusted p within the confirmatory family (present only for confirmatory tests); `.fam` says confirmatory or
exploratory. `.pct` variants of precision and recall are percentages without the percent sign (`.pct.full` includes it).
`<d>` is a design (Afau, Agrp, A, B, Btraj, Brel, Btrajrel, Bnosens, Btrajnosens); `<m>` a model (logreg, lightgbm,
mlp, resnet, ft, nnpu, nnpu_pi0.5, nnpu_pi2, nnpu_pi5) or a baseline (base_prior, base_volume, base_opioid, base_drop).

## Key families

| family | meaning |
|---|---|
| `<ds>.<d>.<m>.<metric>[.lo/.hi/.ci/.full]` | seed-mean metric with shared-bootstrap CI. Metrics: auroc, auprc, lift (AUPRC lift = AUPRC / prevalence), p100/p500/p1000, r100/r500/r1000 (fractions), p500x (precision-at-500 multiple = P@500 / prevalence; CI scales the P@500 CI by the point prevalence), p500_lift (alias of p500x) |
| `<ds>.<d>.<m>.{p,r}{100,500,1000}.pct[.full]` | precision and recall in percent |
| `<ds>.<d>.<m>.{auroc,auprc}.sd`, `.nseeds`, `.n`, `.npos`, `.prev` | seed SD, number of seeds, test rows, test positives, test prevalence in percent |
| `<ds>.<d>.<m>.{valauroc,valauprc,params,trainsec,predms}` | selection scores (seed mean), parameters, training seconds, prediction ms per 1,000 rows |
| `<ds>.best.<d>.{auroc,auprc,lift,p500,r1000}.{model,key}`, `<ds>.bestdeep.<d>.{model,key}` | best of the six main models in a design |
| `<ds>.besttc.{model,key,design,designlabel}` and `<ds>.besttc.{auroc,auprc,lift,p500x,p500,r500,r1000}[...]` | best time-correct model (highest AUPRC among the six main models in B and Btraj) with its metrics |
| `<ds>.paired.<da>.<ma>_vs_<db>_<mb>.<metric>[.ci/.full/.p/.holm/.fam/.pct]` | paired difference (da,ma) minus (db,mb) on shared weights. Metrics: auroc, auprc, lift, p/r at 100/500/1000. Model-vs-LightGBM tests read `B.mlp_vs_B_lightgbm` = MLP minus LightGBM (negative = LightGBM better). Design contrasts read `A.lightgbm_vs_B_lightgbm`, `Btraj.lightgbm_vs_B_lightgbm`. Baselines: `B.lightgbm...` vs `B.base_drop` appear as `B.base_drop_vs_B_lightgbm` |
| `<ds>.infl.<m>.<metric>[...]`, `.A`, `.B`, `.ratio` | design A minus design B for the same model ("inflation"), with the two values and A/B ratio |
| `<ds>.crossroot.<d>.<m>.<metric>` | v3 minus v2, same design and model (present only when a v2 root is in the shared files) |
| `v2.<ds>.<d>.<m>...`, `v2.<ds>.paired...`, `v2.<ds>.infl...`, `v2.<ds>.<d>.<m>.{citl,...}` | the same families for the v2 runs (supplement) |
| `<ds>.<d>.<m>.{citl,citlratio,slope,intercept,bss,brier,brierconst,top500obs,top500pred,top01obs,top01pred}` | calibration: mean predicted minus observed rate; mean predicted / observed; recalibration slope and intercept (point only); Brier skill score; Brier score and the constant-predictor Brier score; observed and predicted rate (percent) in the top 500 and top 0.1% (percent) |
| `<ds>.data.<d>.{train,test}.{n,pos}`, `.test.prev[.pct]`, `.val.pos`, `.val.removed`, `.release.y<Y>`, `.info.<field>` | cohort size for each design, taken from the run records (info fields are the scalar entries of the design record) |
| `<ds>.data.y<Y>.*`, `.data.test.*`, `.data.train.*`, `.data.val.*`, `.data.features.*`, `.data.leie.*` | cohort and label counts by feature year (unchanged scheme) |
| `<ds>.fam.<d>.<m>.<family>.{auroc,auprc,lift,r500,r1000,rfull500,rfull1000}[.sd]`, `<ds>.fam.<d>.<family>.npos` | per exclusion-type family (fraud, cs, lic, other), restricted-list recall `r*` and full-ranking recall `rfull*`; mean and SD over seeds (no CI: not in the shared files) |
| `<ds>.tte.<d>.<m>.{all,y2023,y2024}.{auroc,auprc,lift,r500,r1000,rfull500,rfull1000}`, `<ds>.tte.<d>.{y2023,y2024}.{npos,share}` | time to exclusion: positives first excluded in 2023 vs 2024; `rfull1000` = share of that subgroup caught in the top 1,000 of the full ranking |
| `<ds>.types.<code>.{family,mandatory,A,Btrain,Bval,Btest}`, `<ds>.types.total.*` | positives per LEIE exclusion type (a prescriber with several types counts once per type) |
| `<ds>.groupings.<d>.<grouping>.<family>.{npos,share,auroc,auprc}`, `<ds>.fraudshare.<d>.{paper,mandatory,altfraud}[.n]` | alternative family groupings (paper; mandatory vs permissive; FAU-style fraud set) and the share of positives labelled fraud under each (percent) |
| `<ds>.npi.{all,window,y<Y>,type.<code>}.{rows,with,without,share,ind_rows,ind_with,ind_share}` | LEIE NPI coverage (share in percent) |
| `<ds>.link.{wo,wi}.<field>[.<sub>]` | name-plus-state linkage of LEIE rows excluded 2023--2024 against 2022 Part D prescribers (`wo` rows without NPI, `wi` rows with NPI as a check of the matcher) |
| `<ds>.fair.hr.<d>.<m>.{type,state}.{n,<i>.group,<i>.ratio,<i>.nflag,<i>.nbase,<i>.precision[.ci],<i>.recall,overall_precision,overall_recall}` | groups with the largest flag-share to base-share ratio at k = 500 (ordered by ratio; precision and recall in percent; cells below 11 are not written) |
| `<ds>.fair.gw.<d>.<m>.<group_var>.{ngroups,ngroups_shown,max_ratio}`, `<ds>.fair.<d>.<m>.<group>.{tvd,max_ratio,...}` | group-wise fairness summary (the second form needs `summary_fairness.csv` in the root) |
| `<ds>.sens.<d>.<m>.{auroc,auprc,lift,p500,r500}[.sd]`, `<ds>.sens.<d>.{n,npos,nexcl,nposexcl,prev}` | test set without validation-year positives: seed-mean point estimates only (no CI), set sizes |
| `tune.<family>.{trials,chosen.trial,chosen.valauroc,chosen.<param>,default.valauroc,valauroc.min,valauroc.max,gain,t<k>.valauroc}`, `tune.{ntrials,rngseed,design}` | equal-budget tuning facts (family = lightgbm, mlp, resnet, ft) |
| `<ds>.ratio.<da>_vs_<db>.{auprc,lift,auroc}` | ratio of LightGBM point values, design da over design db (Afau, Agrp, A, Brel, Btraj over B) |
| `name.design.<d>`, `name.model.<m>` | display names |

The earlier first-grid (`<ds>.v1.*`), ECE and per-seed-bootstrap keys are not produced any more.
"""


def build_keys():
    K = Keys()
    for ds in rio.DATASETS:
        S = load_summaries(ds)
        data_keys(K, ds, S)
        main_keys(K, ds, S)
        paired_keys(K, ds, S)
        cal_keys(K, ds, S)
        if S["v2"] is not None:
            main_keys(K, ds, S, v2=True)
            paired_keys(K, ds, S, v2=True)
            cal_keys(K, ds, S, v2=True)
            cross_keys(K, ds, S)
        sens_keys(K, ds, S)
        if ds == "partd":
            tte_keys(K, ds, S)
            types_keys(K, ds, S)
            npi_keys(K, ds, S)
            fair_keys(K, ds, S)
    tune_keys(K)
    return K


def _expand(pat):
    """Expand {a,b} groups and drop [..] optional parts: 'x.{a,b}.y[.full]' -> ['x.a.y', 'x.b.y']."""
    pat = re.sub(r"\[[^\]]*\]", "", pat)
    m = re.search(r"\{([^{}]*)\}", pat)
    if not m:
        return [pat]
    out = []
    for opt in m.group(1).split(","):
        out += _expand(pat[:m.start()] + opt + pat[m.end():])
    return out


def needed_keys():
    p = MANDIR / "needed_keys.txt"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.split(" = ")[0]
        line = re.sub(r"\s{2,}\(.*$", "", line)
        for chunk in re.split(r"\s*;\s*|\s+and\s+|,\s+", line):
            chunk = chunk.strip()
            if not chunk:
                continue
            if "{" in chunk and "[.full]" in chunk:
                chunk = chunk.replace("[.full]", "")
            out += _expand(chunk)
    return out


def used_keys():
    """Keys referenced by \\num{...} in main.tex and supplement.tex (templates with macros are skipped)."""
    out = {}
    for f in ("main.tex", "supplement.tex"):
        p = MANDIR / f
        if p.exists():
            for k in re.findall(r"\\num\{([^{}]*)\}", p.read_text(encoding="utf-8")):
                if "\\" not in k and "#" not in k:
                    out.setdefault(k, set()).add(f)
    return out


def write_all(K):
    MANDIR.mkdir(parents=True, exist_ok=True)
    lines = [HEADER] + [r"\expandafter\def\csname num@" + k + r"\endcsname{" + rio.us(K[k]) + "}" for k in sorted(K)]
    (MANDIR / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    md = [KEY_DOC, "", "## All keys", "", "| key | value |", "|---|---|"] + [f"| `{k}` | `{K[k]}` |" for k in sorted(K)]
    (MANDIR / "numbers_keys.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    used = used_keys()
    miss = sorted(k for k in used if k not in K)
    body = [f"{k}    ({', '.join(sorted(used[k]))})" for k in miss]
    (MANDIR / "missing_keys.txt").write_text(
        f"# \\num keys used in main.tex / supplement.tex that make_numbers.py did not produce ({len(miss)} of {len(used)})\n"
        + "\n".join(body) + "\n", encoding="utf-8")
    return miss, len(used)


def main():
    rio.configure(extra=None)
    K = build_keys()
    miss, nused = write_all(K)
    need = needed_keys()
    nmiss = [k for k in need if k not in K]
    print(f"keys written: {len(K)}; text uses {nused}, missing {len(miss)} (see manuscript/missing_keys.txt)")
    print(f"needed_keys.txt: {len(need)} keys, {len(nmiss)} missing")
    parts = {ds: sum(1 for k in K if k.startswith(ds + ".")) for ds in rio.DATASETS}
    print("keys per dataset:", parts, "| v2:", sum(1 for k in K if k.startswith("v2.")), "| tune:", sum(1 for k in K if k.startswith("tune.")))


if __name__ == "__main__":
    main()
