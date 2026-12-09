"""Extra reporting analyses (protocol amendment 12, item h). Aggregates only, written to results/extra/.

  1  fairness_groupwise.csv, fairness_high_ratio.csv   group-wise flag share, recall, precision, FPR at top 500 / 1000
  2  time_to_exclusion.csv                             recall and ranking metrics by exclusion year and family
  3  exclusion_types.csv, family_groupings_results.csv exclusion-type counts; family results under alternative groupings
  4  npi_coverage.csv, npi_linkage.json                LEIE rows with / without an NPI; name+state linkage estimate

  python extra_analyses.py                 # everything
  python extra_analyses.py --only 1 3      # selected parts

NPIs and names are used in memory only (row alignment, linkage); no output holds an identifier. Every count
between 1 and 10 (CMS small-cell rule, MIN_CELL = 11) is suppressed (left empty); derived rates that would reveal
it are left empty too. Zero counts are shown. There is no complementary suppression.
"""
import argparse
from pathlib import Path
import json
import os
import re
import time

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import numpy as np
import pandas as pd

import data as D
from common import CODE, FAMILIES, FAMILY_TYPES, LEIE, ROOT, get_logger, proc_path, raw_path
from evaluate import MIN_CELL, point_metrics

RES = ROOT / "results"
EXTRA = RES / "extra"
KS = [500, 1000]
TEST_YEAR = 2022
GROUPINGS_JSON = CODE / "family_groupings.json"
log = get_logger("extra")

TYPE_DESC = {
    "1128a1": "mandatory: conviction of program-related crimes",
    "1128a2": "mandatory: conviction relating to patient abuse or neglect",
    "1128a3": "mandatory: felony conviction relating to health care fraud",
    "1128a4": "mandatory: felony conviction relating to controlled substances",
    "1128b1": "permissive: misdemeanour conviction relating to health care fraud",
    "1128b2": "permissive: conviction relating to obstruction of an investigation or audit",
    "1128b3": "permissive: misdemeanour conviction relating to controlled substances",
    "1128b4": "permissive: licence revocation, suspension or surrender",
    "1128b5": "permissive: exclusion or suspension under a federal or state health care program",
    "1128b6": "permissive: claims for excessive charges, unnecessary services or poor quality",
    "1128b7": "permissive: fraud, kickbacks and other prohibited activities",
    "1128b8": "permissive: entities controlled by a sanctioned individual",
    "1128b11": "permissive: failure to supply payment information",
    "1128b12": "permissive: failure to grant immediate access",
    "1128b14": "permissive: default on health education loan or scholarship obligations",
    "1128b15": "permissive: individuals controlling a sanctioned entity",
    "1128b16": "permissive: making false statements or misrepresentation in an application",
    "1128Aa": "civil monetary penalties law (section 1128A)",
    "1156": "peer review organisation exclusion (section 1156)",
    "1160": "section 1160 exclusion",
    "BRCH CIA": "breach of corporate integrity agreement",
    "BRCH SA": "breach of settlement agreement",
}


# ------------------------------------------------------------------ small helpers
def sup(a):
    """Suppress counts in 1..MIN_CELL-1 (float array, NaN = suppressed)."""
    a = np.asarray(a, dtype=float).copy()
    a[(a > 0) & (a < MIN_CELL)] = np.nan
    return a


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    ok = np.isfinite(k) & np.isfinite(n) & (n > 0)
    nn = np.where(ok, n, 1.0)
    p = np.where(ok, k, 0.0) / nn
    den = 1 + z * z / nn
    c = (p + z * z / (2 * nn)) / den
    h = z * np.sqrt(p * (1 - p) / nn + z * z / (4 * nn * nn)) / den
    return np.where(ok, np.clip(c - h, 0, 1), np.nan), np.where(ok, np.clip(c + h, 0, 1), np.nan)


def list_runs(designs):
    """{(design, model): [(seed, dir), ...]} for finished runs (main models; nnPU prior-sensitivity runs excluded)."""
    out = {}
    for d in sorted(RES.glob("*__*__seed*")):
        m = re.fullmatch(r"(A|B|Btraj)__(.+)__seed(\d+)", d.name)
        if not m or m.group(1) not in designs or m.group(2).startswith("nnpu_pi"):
            continue
        if not (d / "metrics.json").exists() or not (d / "preds.npz").exists():
            continue
        out.setdefault((m.group(1), m.group(2)), []).append((int(m.group(3)), d))
    return {k: sorted(v) for k, v in out.items()}


def load_preds(d):
    z = np.load(d / "preds.npz")
    return z["idx"], z["score"].astype(np.float64), z["y"].astype(np.int8), z["fam"]


def ranking(score):
    return np.argsort(-score, kind="stable")


_cache = {}


def test_table():
    """Test-year feature table columns (identifier kept only for in-memory row alignment)."""
    if "tab" not in _cache:
        f = pd.read_parquet(proc_path("features", TEST_YEAR), columns=["npi", "state_code", "type_code", "rural"])
        lab = pd.read_parquet(proc_path("labels", TEST_YEAR))
        if not np.array_equal(f["npi"].to_numpy(), lab["npi"].to_numpy()):
            raise ValueError("feature/label rows misaligned")
        _cache["tab"] = (f, lab)
    return _cache["tab"]


def leie_all():
    """All LEIE rows with parsed fields (kept in memory only)."""
    if "leie" not in _cache:
        d = pd.read_csv(LEIE, dtype=str, usecols=["LASTNAME", "FIRSTNAME", "BUSNAME", "NPI", "STATE", "EXCLTYPE", "EXCLDATE"])
        d = d.fillna("")
        for c in d.columns:
            d[c] = d[c].str.strip()
        d["has_npi"] = d["NPI"].str.fullmatch(r"\d{10}") & (d["NPI"] != "0000000000")
        d["npi"] = np.where(d["has_npi"], d["NPI"], "0").astype(np.int64)
        d["date"] = pd.to_datetime(d["EXCLDATE"], format="%Y%m%d", errors="coerce")
        d["year"] = d["date"].dt.year
        d["individual"] = d["LASTNAME"] != ""
        d = d.rename(columns={"EXCLTYPE": "etype"})
        _cache["leie"] = d
    return _cache["leie"]


# ------------------------------------------------------------------ 1. fairness
def group_arrays():
    f, _ = test_table()
    cat = D.catalog()
    names = {"state": ["UNK"] + cat["state"], "type": ["Unknown"] + cat["type"],
             "rurality": ["RUCA unknown", "Urban (RUCA 1-3)", "Rural (RUCA 4-10)"]}
    arr = {"state": f["state_code"].to_numpy().astype(np.int64), "type": f["type_code"].to_numpy().astype(np.int64),
           "rurality": f["rural"].to_numpy().astype(np.int64) + 1}
    for g in arr:
        if arr[g].min() < 0 or arr[g].max() >= len(names[g]):
            names[g] = names[g] + [f"code{c}" for c in range(len(names[g]), int(arr[g].max()) + 1)]
    return arr, names


def fairness_rows(design, model, seed, gname, names, base, pos, flag, tp, k, tp_all):
    """One block of rows (one group variable, one k) for one seed or the seed-mean (float count arrays)."""
    keep = base >= MIN_CELL
    n_base, n_pos = base[keep], pos[keep]
    n_flag, n_tp = flag[keep], tp[keep]
    n_fp, n_neg = n_flag - n_tp, n_base - n_pos
    s_base, s_pos, s_flag, s_tp, s_fp, s_neg = sup(n_base), sup(n_pos), sup(n_flag), sup(n_tp), sup(n_fp), sup(n_neg)
    base_share = n_base / base.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (n_flag / k) / base_share
        recall = np.where(n_pos > 0, n_tp / np.maximum(n_pos, 1), np.nan)
        prec = np.where(n_flag > 0, n_tp / np.maximum(n_flag, 1), np.nan)
        fpr = np.where(n_neg > 0, n_fp / np.maximum(n_neg, 1), np.nan)
    bad_flag = np.isnan(s_flag)
    out = pd.DataFrame({
        "design": design, "model": model, "seed": seed, "group_var": gname,
        "group": np.array(names)[np.flatnonzero(keep)], "k": k,
        "n_base": s_base, "n_pos": s_pos, "n_flag": s_flag, "n_tp": s_tp, "n_fp": s_fp,
        "base_share": base_share, "flag_share": np.where(bad_flag, np.nan, n_flag / k),
        "ratio": np.where(bad_flag, np.nan, ratio),
        "recall": np.where(np.isnan(s_tp) | np.isnan(s_pos), np.nan, recall),
        "precision": np.where(np.isnan(s_tp) | bad_flag, np.nan, prec),
        "fpr": np.where(np.isnan(s_fp) | np.isnan(s_neg), np.nan, fpr)})
    out["suppressed"] = out[["n_pos", "n_flag", "n_tp", "n_fp"]].isna().any(axis=1)
    out.attrs["tp_all"] = tp_all
    return out


def run_fairness(designs=("B", "Btraj"), high_models=("lightgbm",)):
    arr, names = group_arrays()
    runs = list_runs(set(designs))
    frames, overall = [], {}
    for (design, model), rl in sorted(runs.items()):
        t0 = time.time()
        acc = {g: {"base": None, "pos": None, "flag": {k: [] for k in KS}, "tp": {k: [] for k in KS}} for g in arr}
        tp_all = {k: [] for k in KS}
        seeds = []
        for seed, d in rl:
            idx, score, y, _ = load_preds(d)
            order = ranking(score)
            seeds.append(seed)
            for k in KS:
                tp_all[k].append(int(y[order[:k]].sum()))
            for g, a in arr.items():
                gi, n = a[idx], len(names[g])
                a_ = acc[g]
                if a_["base"] is None:
                    a_["base"] = np.bincount(gi, minlength=n).astype(float)
                    a_["pos"] = np.bincount(gi[y == 1], minlength=n).astype(float)
                    a_["n_pos_total"] = int(y.sum())
                for k in KS:
                    top = order[:k]
                    a_["flag"][k].append(np.bincount(gi[top], minlength=n).astype(float))
                    a_["tp"][k].append(np.bincount(gi[top][y[top] == 1], minlength=n).astype(float))
        for g in arr:
            a_ = acc[g]
            for k in KS:
                F, T = np.array(a_["flag"][k]), np.array(a_["tp"][k])
                for j, seed in enumerate(seeds):
                    frames.append(fairness_rows(design, model, seed, g, names[g], a_["base"], a_["pos"], F[j], T[j], k, tp_all[k][j]))
                fm = fairness_rows(design, model, "mean", g, names[g], a_["base"], a_["pos"], F.mean(0), T.mean(0), k,
                                   float(np.mean(tp_all[k])))
                frames.append(fm)
        for k in KS:
            overall[(design, model, k)] = (float(np.mean(tp_all[k])), acc["rurality"]["pos"].sum())
        log.info("fairness %s/%s: %d seeds, %.0fs", design, model, len(seeds), time.time() - t0)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(EXTRA / "fairness_groupwise.csv", index=False, float_format="%.6g")
    log.info("fairness_groupwise.csv: %d rows", len(df))
    # short list: types and states with flag/base ratio >= 2 and at least 11 flags (seed-mean)
    hi = df[(df.seed.astype(str) == "mean") & df.group_var.isin(["type", "state"]) & df.model.isin(high_models)
            & (df.ratio >= 2) & (df.n_flag >= MIN_CELL)].copy()
    tpm = np.round(hi.n_tp.to_numpy(dtype=float))
    fm_ = np.round(hi.n_flag.to_numpy(dtype=float))
    pm = np.round(hi.n_pos.to_numpy(dtype=float))
    hi["precision_ci_lo"], hi["precision_ci_hi"] = wilson(tpm, fm_)
    hi["recall_ci_lo"], hi["recall_ci_hi"] = wilson(tpm, pm)
    hi["overall_precision"] = [overall[(r.design, r.model, r.k)][0] / r.k for r in hi.itertuples()]
    hi["overall_recall"] = [overall[(r.design, r.model, r.k)][0] / overall[(r.design, r.model, r.k)][1] for r in hi.itertuples()]
    hi = hi.drop(columns=["seed", "n_fp", "fpr", "suppressed"]).sort_values(["design", "model", "k", "ratio"], ascending=[True, True, True, False])
    hi.to_csv(EXTRA / "fairness_high_ratio.csv", index=False, float_format="%.6g")
    log.info("fairness_high_ratio.csv: %d rows", len(hi))


# ------------------------------------------------------------------ shared: exclusion-type flags per test row
def exclusion_year_and_flags(group_defs, window):
    """Table-level arrays for the test-year feature table.
    window=True: LEIE rows dated in [TEST_YEAR+1, TEST_YEAR+2] (design B label); False: any LEIE row (design A).
    Returns (first_year int16 array (0 = none), {grouping: bool matrix (N, n_family)}, {grouping: family names})."""
    f, _ = test_table()
    npi = f["npi"].to_numpy()
    L = leie_all()
    L = L[L["has_npi"] & L["date"].notna()]
    if window:
        L = L[(L["date"] >= pd.Timestamp(TEST_YEAR + 1, 1, 1)) & (L["date"] <= pd.Timestamp(TEST_YEAR + 2, 12, 31))]
    pos = pd.Index(npi).get_indexer(L["npi"].to_numpy())
    ok = pos >= 0
    L, pos = L[ok], pos[ok]
    first = np.zeros(len(npi), np.int16)
    yrs = pd.DataFrame({"p": pos, "y": L["year"].to_numpy()}).groupby("p")["y"].min()
    first[yrs.index.to_numpy()] = yrs.to_numpy()
    flags, fnames = {}, {}
    types = L["etype"].str.lower().to_numpy()
    for gname, (fam_names, assign) in group_defs.items():
        fi = np.array([fam_names.index(assign(t)) for t in types], dtype=int)
        M = np.zeros((len(npi), len(fam_names)), bool)
        M[pos, fi] = True
        flags[gname], fnames[gname] = M, fam_names
    return first, flags, fnames


def mandatory_type(t):
    """1128(a)(1)-(a)(4) and (c)(3)(G) exclusions are mandatory; (b) exclusions are permissive."""
    return bool(re.fullmatch(r"1128a\d+|1128c3g.*", t.lower()))


def grouping_defs():
    paper_map = {t.lower(): f for f, ts in FAMILY_TYPES.items() for t in ts}
    alt = [t.lower() for t in json.loads(GROUPINGS_JSON.read_text(encoding="utf-8"))["alt_fraud"]]

    L = leie_all()
    present = set(L["etype"].str.lower())
    log.info("alt_fraud codes found in LEIE: %s; not found: %s", sorted(c for c in alt if c in present),
             sorted(c for c in alt if c not in present))

    def mp(t):
        if mandatory_type(t):
            return "mandatory_1128a"
        if re.fullmatch(r"1128b\d+", t):
            return "permissive_1128b"
        return "other_authority"
    return {"paper": (FAMILIES, lambda t: paper_map.get(t, "other")),
            "mandatory_vs_permissive": (["mandatory_1128a", "permissive_1128b", "other_authority"], mp),
            "alt_fraud": (["alt_fraud", "other"], lambda t: "alt_fraud" if t in alt else "other")}


# ------------------------------------------------------------------ 2. time to exclusion
def sub_metrics(y, score, order, sub, ks):
    """Subgroup positives vs all negatives: AUROC, AUPRC, recall@k (inside that restricted list) and
    recall@k in the full ranking."""
    n_sub = int(sub.sum())
    m = (y == 0) | sub
    pm = point_metrics(sub[m].astype(np.int8), score[m], ks)
    out = {"auroc": pm["auroc"], "auprc": pm["auprc"], "n_pos": n_sub}
    for k in ks:
        out[f"r@{k}"] = pm[f"r@{k}"]
        out[f"rfull@{k}"] = float(sub[order[:k]].sum()) / n_sub
    return out


def summarise(rows, keys):
    """rows: list of dicts with numeric metrics per seed -> mean/sd per key, with n_seeds."""
    df = pd.DataFrame(rows)
    res = {}
    for c in keys:
        res[f"{c}_mean"] = df[c].mean()
        res[f"{c}_sd"] = df[c].std(ddof=1) if len(df) > 1 else 0.0
    res["n_seeds"] = len(df)
    return res


def run_time_to_exclusion(designs=("B", "Btraj")):
    f, _ = test_table()
    first, _, _ = exclusion_year_and_flags({}, window=True)
    runs = list_runs(set(designs))
    out = []
    metric_keys = ["auroc", "auprc"] + [f"{p}@{k}" for p in ("r", "rfull") for k in KS]
    for (design, model), rl in sorted(runs.items()):
        t0 = time.time()
        per = {}
        for seed, d in rl:
            idx, score, y, fam = load_preds(d)
            order = ranking(score)
            yr = first[idx]
            subs = {"all_positives": y == 1, "excl_2023": (y == 1) & (yr == TEST_YEAR + 1),
                    "excl_2024": (y == 1) & (yr == TEST_YEAR + 2)}
            for j, fn in enumerate(FAMILIES):
                subs[f"family_{fn}"] = (y == 1) & (fam[:, j] == 1)
            for name, sub in subs.items():
                if sub.sum() >= 5:
                    per.setdefault(name, []).append(sub_metrics(y, score, order, sub, KS))
        npos_all = per["all_positives"][0]["n_pos"]
        for name, rows in per.items():
            n_pos = rows[0]["n_pos"]
            rec = {"design": design, "model": model, "subgroup": name,
                   "n_pos": np.nan if 0 < n_pos < MIN_CELL else n_pos, "share_of_positives": n_pos / npos_all}
            if n_pos >= MIN_CELL:
                rec.update(summarise(rows, metric_keys))
                rec["auprc_chance"] = n_pos / (n_pos + len(y) - npos_all)
            out.append(rec)
        log.info("time-to-exclusion %s/%s: %.0fs", design, model, time.time() - t0)
    pd.DataFrame(out).to_csv(EXTRA / "time_to_exclusion.csv", index=False, float_format="%.6g")
    log.info("time_to_exclusion.csv: %d rows", len(out))


# ------------------------------------------------------------------ 3. exclusion types and family groupings
def leie_types_for(npis, lo=None, hi=None):
    """Unique (npi, type) pairs for LEIE rows of the given NPI set within an optional date window."""
    L = leie_all()
    L = L[L["has_npi"] & L["date"].notna()]
    if lo is not None:
        L = L[(L["date"] >= lo) & (L["date"] <= hi)]
    L = L[L["npi"].isin(npis)]
    return L[["npi", "etype"]].drop_duplicates()


def run_exclusion_types():
    f, lab = test_table()
    npi_all = f["npi"].to_numpy()
    win = lambda y: (pd.Timestamp(y + 1, 1, 1), pd.Timestamp(y + 2, 12, 31))
    cols = {}
    # design A test: ever-excluded prescribers among the rows of the A test split
    rA = list_runs({"A"})
    idxA, _, yA, _ = load_preds(next(iter(rA.values()))[0][1])
    cols["n_A_test"] = (int(yA.sum()), leie_types_for(npi_all[idxA[yA == 1]]))
    rB = list_runs({"B"})
    idxB, _, yB, _ = load_preds(rB[("B", "lightgbm")][0][1])
    cols["n_B_test"] = (int(yB.sum()), leie_types_for(npi_all[idxB[yB == 1]], *win(TEST_YEAR)))
    cfg_B = json.loads((CODE / "config.json").read_text(encoding="utf-8"))["design_B"]
    train_pos = {}
    for y in cfg_B["train"] + [cfg_B["val"]]:
        l = pd.read_parquet(proc_path("labels", y), columns=["npi", "label_future", "dropped"])
        train_pos[y] = l["npi"].to_numpy()[(l["label_future"].to_numpy() == 1) & (l["dropped"].to_numpy() == 0)]
    tr_pairs, tr_n = [], 0
    for y in cfg_B["train"]:  # prescriber-years, as in the training rows
        tr_pairs.append(leie_types_for(train_pos[y], *win(y)))
        tr_n += len(train_pos[y])
    cols["n_B_train"] = (tr_n, pd.concat(tr_pairs))
    overlap = np.unique(np.concatenate([train_pos[y] for y in cfg_B["train"]]))
    vp = train_pos[cfg_B["val"]]
    vp = vp[~np.isin(vp, overlap)]  # entity-disjoint validation, as in data.make_design
    cols["n_B_val"] = (len(vp), leie_types_for(vp, *win(cfg_B["val"])))
    # per-year pairs concatenated -> count pairs (a prescriber-year per type)
    tab = {}
    for c, (n_pos, pairs) in cols.items():
        cnt = pairs["etype"].value_counts()
        tab[c] = cnt
    df = pd.DataFrame(tab).fillna(0).astype(int)
    order = [c for c in ["n_A_test", "n_B_train", "n_B_val", "n_B_test"]]
    df = df[order].sort_values("n_B_test", ascending=False)
    df.insert(0, "type", df.index)
    df.insert(1, "description", [TYPE_DESC.get(t, "") for t in df["type"]])
    paper = {t: f_ for f_, ts in FAMILY_TYPES.items() for t in ts}
    df.insert(2, "paper_family", [paper.get(t, "other") for t in df["type"]])
    df.insert(3, "mandatory", ["mandatory" if mandatory_type(t) else
                               ("permissive" if re.fullmatch(r"1128b\d+", t.lower()) else "other") for t in df["type"]])
    for c in order:
        df[c] = sup(df[c])
    tot = pd.DataFrame([{"type": "TOTAL_POSITIVES", "description": "prescribers (train: prescriber-years) with label 1; "
                         "a prescriber with several types counts once per type above", "paper_family": "", "mandatory": "",
                         **{c: float(cols[c][0]) for c in order}}])
    out = pd.concat([df, tot], ignore_index=True)
    for c in order:
        out[c] = out[c].astype("Int64")
    out.to_csv(EXTRA / "exclusion_types.csv", index=False)
    log.info("exclusion_types.csv: %d types", len(df))


def run_family_groupings(model="lightgbm"):
    defs = grouping_defs()
    rows = []
    shares = {}
    for design, window in (("B", True), ("A", False)):
        _, flags, fnames = exclusion_year_and_flags(defs, window=window)
        rl = list_runs({design}).get((design, model))
        if not rl:
            log.warning("no %s/%s runs", design, model)
            continue
        per = {}
        for seed, d in rl:
            idx, score, y, fam = load_preds(d)
            order = ranking(score)
            for gname, M in flags.items():
                Mi = M[idx]
                if gname == "paper":  # sanity: LEIE-derived flags equal the stored family flags
                    if not np.array_equal(Mi & (y[:, None] == 1), fam.astype(bool) & (y[:, None] == 1)):
                        log.warning("%s seed %d: paper-grouping flags differ from preds fam", design, seed)
                for j, fn in enumerate(fnames[gname]):
                    sub = (y == 1) & Mi[:, j]
                    if sub.sum() >= 5:
                        per.setdefault((gname, fn), []).append(sub_metrics(y, score, order, sub, [500]))
            n_pos = int(y.sum())
        for (gname, fn), rr in per.items():
            n = rr[0]["n_pos"]
            rec = {"design": design, "model": model, "grouping": gname, "family": fn,
                   "n_pos": np.nan if 0 < n < MIN_CELL else n, "share_of_positives": n / n_pos}
            if n >= MIN_CELL:
                rec.update(summarise(rr, ["auroc", "auprc", "r@500", "rfull@500"]))
            rows.append(rec)
    pd.DataFrame(rows).to_csv(EXTRA / "family_groupings_results.csv", index=False, float_format="%.6g")
    log.info("family_groupings_results.csv: %d rows", len(rows))


# ------------------------------------------------------------------ 4. LEIE NPI coverage and linkage
def norm(s):
    return s.str.upper().str.replace(r"[^A-Z]", "", regex=True)


def run_npi_coverage():
    L = leie_all()
    rows = []

    def block(sub, kind, key):
        n, w = len(sub), int(sub["has_npi"].sum())
        ind = sub[sub["individual"]]
        ni, wi = len(ind), int(ind["has_npi"].sum())
        rows.append({"breakdown": kind, "key": key, "n_rows": n, "n_with_npi": w, "n_without_npi": n - w,
                     "share_with_npi": w / n if n else np.nan, "n_individual_rows": ni, "n_individual_with_npi": wi,
                     "n_individual_without_npi": ni - wi, "share_individual_with_npi": wi / ni if ni else np.nan})
    block(L, "overall", "all years")
    block(L[(L["year"] >= TEST_YEAR + 1) & (L["year"] <= TEST_YEAR + 2)], "overall", f"{TEST_YEAR + 1}-{TEST_YEAR + 2}")
    for y in range(2010, 2027):
        block(L[L["year"] == y], "year", str(y))
    for t, sub in L.groupby("etype"):
        block(sub, "type", t)
    df = pd.DataFrame(rows)
    # suppress small count cells (1-10) and the shares that depend on them
    for c in ["n_rows", "n_with_npi", "n_without_npi", "n_individual_rows", "n_individual_with_npi", "n_individual_without_npi"]:
        df[c] = sup(df[c])
    df.loc[df[["n_rows", "n_with_npi", "n_without_npi"]].isna().any(axis=1), "share_with_npi"] = np.nan
    df.loc[df[["n_individual_rows", "n_individual_with_npi", "n_individual_without_npi"]].isna().any(axis=1),
           "share_individual_with_npi"] = np.nan
    df.to_csv(EXTRA / "npi_coverage.csv", index=False, float_format="%.6g")
    log.info("npi_coverage.csv: %d rows", len(df))


def run_npi_linkage():
    L = leie_all()
    L = L[L["individual"] & (L["year"] >= TEST_YEAR + 1) & (L["year"] <= TEST_YEAR + 2)].copy()
    pdf = pd.read_csv(raw_path(TEST_YEAR), dtype=str,
                      usecols=["Prscrbr_NPI", "Prscrbr_Last_Org_Name", "Prscrbr_First_Name", "Prscrbr_State_Abrvtn", "Prscrbr_Ent_Cd"])
    pdf = pdf[pdf["Prscrbr_Ent_Cd"].str.strip() == "I"].copy()
    pdf["npi"] = pd.to_numeric(pdf["Prscrbr_NPI"], errors="coerce")
    pdf = pdf[pdf["npi"].notna()]
    pdf["npi"] = pdf["npi"].astype(np.int64)
    pdf["key"] = (norm(pdf["Prscrbr_Last_Org_Name"].fillna("")) + "|" + norm(pdf["Prscrbr_First_Name"].fillna("")) + "|"
                  + pdf["Prscrbr_State_Abrvtn"].fillna("").str.strip().str.upper())
    cnt = pdf["key"].value_counts()
    uniq_npi = pdf[pdf["key"].map(cnt) == 1].set_index("key")["npi"]
    L["key"] = norm(L["LASTNAME"]) + "|" + norm(L["FIRSTNAME"]) + "|" + L["STATE"].str.upper()
    L["n_match"] = L["key"].map(cnt).fillna(0).astype(int)
    f, lab = test_table()
    status = pd.Series(np.where(lab["dropped"].to_numpy() == 1, "dropped",
                                np.where(lab["label_future"].to_numpy() == 1, "positive", "negative")), index=f["npi"].to_numpy())
    res = {"leie_window": f"{TEST_YEAR + 1}-{TEST_YEAR + 2}", "partd_year": TEST_YEAR,
           "match_key": "normalised last name | normalised first name | state (letters only, upper case)",
           "n_partd_individual_prescribers": int(len(pdf))}
    no = L[~L["has_npi"]]
    um = no[no["n_match"] == 1]
    st = um["key"].map(uniq_npi).map(status)
    res["rows_without_npi"] = {
        "n_individual_rows": int(len(no)), "n_no_match": int((no["n_match"] == 0).sum()),
        "n_exactly_one_match": int(len(um)), "n_more_than_one_match": int((no["n_match"] > 1).sum()),
        "share_exactly_one": float(len(um) / len(no)), "share_more_than_one": float((no["n_match"] > 1).mean()),
        "unique_matches_by_label_status_in_test_year": {k: int(v) for k, v in st.value_counts().items()},
        "unique_matched_prescribers": int(um["key"].nunique())}
    w = L[L["has_npi"]]
    in_pd = w["npi"].isin(pdf["npi"])
    wi = w[in_pd]
    one = wi["n_match"] == 1
    agree = one & (wi["key"].map(uniq_npi) == wi["npi"])
    res["rows_with_npi"] = {
        "n_individual_rows": int(len(w)), "n_npi_in_partd_year": int(len(wi)),
        "name_state_no_match": int((wi["n_match"] == 0).sum()),
        "name_state_exactly_one_match": int(one.sum()),
        "exactly_one_match_agrees_with_npi": int(agree.sum()),
        "exactly_one_match_disagrees_with_npi": int((one & ~agree).sum()),
        "name_state_more_than_one_match": int((wi["n_match"] > 1).sum()),
        "share_agree_of_npi_rows_in_partd": float(agree.sum() / max(len(wi), 1)),
        "share_agree_of_exactly_one_matches": float(agree.sum() / max(one.sum(), 1)),
        "n_npi_not_in_partd_year": int((~in_pd).sum()),
        "npi_not_in_partd_but_exactly_one_name_state_match": int((w[~in_pd]["n_match"] == 1).sum()),
        "share_npi_not_in_partd_with_exactly_one_match": float((w[~in_pd]["n_match"] == 1).mean()) if (~in_pd).any() else None}

    def small(d):  # suppress counts 1..10 recursively (shares derived from them are removed as well)
        out = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out[k] = small(v)
            elif isinstance(v, int) and not isinstance(v, bool) and 0 < v < MIN_CELL:
                out[k] = None
            else:
                out[k] = v
        return out
    res = small(res)
    (EXTRA / "npi_linkage.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log.info("npi_linkage.json written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", type=int, choices=[1, 2, 3, 4])
    ap.add_argument("--root", default=None, help="results dir to read runs from (default ../results); outputs go to <root>/extra")
    a = ap.parse_args()
    global RES, EXTRA
    if a.root:
        RES = Path(a.root).resolve()
        EXTRA = RES / "extra"
    EXTRA.mkdir(parents=True, exist_ok=True)
    todo = a.only or [1, 2, 3, 4]
    if 1 in todo:
        run_fairness()
    if 2 in todo:
        run_time_to_exclusion()
    if 3 in todo:
        run_exclusion_types()
        run_family_groupings()
    if 4 in todo:
        run_npi_coverage()
        run_npi_linkage()


if __name__ == "__main__":
    main()
