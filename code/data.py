"""Load processed features + labels and build the study designs.

A      naive: label = ever in LEIE, random stratified 80/20 split of one year.
B      time-correct: train 2019-2020, validate 2021 (entity-disjoint), test 2022.
Btraj  design B with the trajectory (year-over-year) feature set added.
Bi     interim variant (train years only, random holdout) - kept for missing-year situations.
Afau   prior-work style: pooled years, listed exclusion types, random stratified row split.
Agrp   as Afau but all rows of a prescriber fall on one side of the split.
Brel   design B years with labels aligned to the public release date of each data year.
Btrajrel  Brel with the trajectory feature set.
Bnosens, Btrajnosens   B / Btraj without state and without beneficiary race and ethnicity features.
Parameters of the added designs are read from design_params.json (loaded once).
NPI is only used internally to build row masks; it is never stored in a Part or in any output.
"""
import json
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import common
from common import CODE, DATA, FAMILIES, FAMILY_TYPES, LEIE, PROC, proc_path

PARTB_PROC = DATA / "partb" / "prepared"


def set_dataset(name="partd"):
    """Point the loaders at Part D (data/processed, default) or Part B (data/partb/prepared) tables."""
    global PROC, proc_path
    if name not in ("partd", "partb"):
        raise ValueError(name)
    PROC = PARTB_PROC if name == "partb" else common.PROC
    proc_path = lambda kind, year: PROC / f"{kind}_{year}.parquet"


# Pooled multi-year designs store idx as (year - KEY_BASE_YEAR) * KEY_STRIDE + row, so a test row is unique
# across data years (no processed table has KEY_STRIDE rows). Single-year designs keep the plain row index.
KEY_STRIDE = 2_000_000
KEY_BASE_YEAR = 2019
ADDED_DESIGNS = ("Afau", "Agrp", "Brel", "Btrajrel", "Bnosens", "Btrajnosens")
SPLIT_SEED = 2022  # fixed seed for random splits (design A split, holdouts)


def feature_spec():
    return json.loads((PROC / "feature_spec.json").read_text(encoding="utf-8"))


def traj_spec():
    return json.loads((PROC / "traj_spec.json").read_text(encoding="utf-8"))


def catalog():
    return json.loads((PROC / "catalog.json").read_text(encoding="utf-8"))


def x_columns(spec=None):
    spec = spec or feature_spec()
    return spec["num"] + spec["z"] + spec["ind"]


@dataclass
class Part:
    X: np.ndarray            # float32 (N, F), NaN = suppressed / not computable
    C: np.ndarray            # int64 (N, 3): state, type, ruca codes
    y: np.ndarray            # int8 label
    fam: np.ndarray          # int8 (N, 4) family flags (fraud, cs, lic, other)
    idx: np.ndarray          # int32 row index into the processed year file (no NPI)
    meta: dict = field(default_factory=dict)  # state/type/rural/minority arrays for fairness
    sens: np.ndarray = None  # int8 mask (test only): 1 = prescriber was a validation-year positive
    stats: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.y)

    def take(self, sel):
        return Part(self.X[sel], self.C[sel], self.y[sel], self.fam[sel], self.idx[sel],
                    {k: v[sel] for k, v in self.meta.items()},
                    None if self.sens is None else self.sens[sel], dict(self.stats))


def concat(parts):
    return Part(np.concatenate([p.X for p in parts]), np.concatenate([p.C for p in parts]),
                np.concatenate([p.y for p in parts]), np.concatenate([p.fam for p in parts]),
                np.concatenate([p.idx for p in parts]),
                {k: np.concatenate([p.meta[k] for p in parts]) for k in parts[0].meta})


def positive_npis(year):
    lab = pd.read_parquet(proc_path("labels", year), columns=["npi", "label_future"])
    return lab["npi"].to_numpy()[lab["label_future"].to_numpy() == 1]


def load_year(year, mode, drop, smoke_neg=None, feature_set="base", exclude_npis=None, flag_npis=None,
              label_fn=None):
    """mode 'fut' (time-correct label) or 'ever' (naive). drop: remove prior-excluded rows.
    exclude_npis: rows of these prescribers are removed (entity-disjoint validation).
    flag_npis: Part.sens = 1 for rows of these prescribers (test sensitivity analysis).
    label_fn: optional callable(npi array) -> (y, keep, fam) that replaces the stored labels
    (y int8, keep bool, fam int8 (N, 4)); mode and drop are then ignored."""
    spec = feature_spec()
    feat = pd.read_parquet(proc_path("features", year),
                           columns=["npi"] + x_columns(spec) + spec["cat"] + spec["meta"])
    lab = pd.read_parquet(proc_path("labels", year))
    npi = feat["npi"].to_numpy()
    if not np.array_equal(npi, lab["npi"].to_numpy()):
        raise ValueError(f"{year}: feature/label rows misaligned")
    cols = x_columns(spec)
    X = feat[cols].to_numpy(dtype=np.float32)
    if feature_set == "traj":
        tr = pd.read_parquet(proc_path("traj", year))
        if not np.array_equal(npi, tr["npi"].to_numpy()):
            raise ValueError(f"{year}: trajectory rows misaligned")
        X = np.hstack([X, tr[traj_spec()].to_numpy(dtype=np.float32)])
    if label_fn is not None:
        y, keep, fam_all = label_fn(npi)
    else:
        y = lab["label_future" if mode == "fut" else "label_ever"].to_numpy()
        keep = np.ones(len(lab), bool)
        if drop:
            keep &= lab["dropped"].to_numpy() == 0
    stats = {"year": year, "rows_after_drop": int(keep.sum()), "pos_after_drop": int((keep & (y == 1)).sum())}
    if exclude_npis is not None:
        hit = keep & np.isin(npi, exclude_npis)
        stats["removed_rows"], stats["removed_positives"] = int(hit.sum()), int((hit & (y == 1)).sum())
        keep &= ~hit
    if smoke_neg is not None:
        rng = np.random.default_rng(123)
        neg = np.flatnonzero(keep & (y == 0))
        m = np.zeros(len(lab), bool)
        m[rng.choice(neg, min(smoke_neg, len(neg)), replace=False)] = True
        keep &= m | (y == 1)
    rows = np.flatnonzero(keep)
    suffix = "fut" if mode == "fut" else "ever"
    if label_fn is not None:
        fam = fam_all[rows].astype(np.int8)
    else:
        fam = lab[[f"fam_{f}_{suffix}" for f in FAMILIES]].to_numpy()[rows].astype(np.int8)
    C = feat[spec["cat"]].to_numpy(dtype=np.int64)[rows]
    meta = {"state": feat["state_code"].to_numpy()[rows], "type": feat["type_code"].to_numpy()[rows],
            "rural": feat["rural"].to_numpy()[rows], "minority": feat["minority_q"].to_numpy()[rows]}
    sens = None
    if flag_npis is not None:
        sens = np.isin(npi[rows], flag_npis).astype(np.int8)
    return Part(X[rows], C, y[rows].astype(np.int8), fam, rows.astype(np.int32), meta, sens, stats)


# ----------------------------------------------------------------------------- added designs
@lru_cache(maxsize=None)
def design_params():
    """Parameters of the added designs (Afau, Agrp, Brel, Btrajrel, *nosens); loaded once."""
    return json.loads((CODE / "design_params.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def leie_table():
    """LEIE rows with a valid NPI: npi, date, type (lower case, as listed), family (as in labels.py)."""
    d = pd.read_csv(LEIE, dtype=str, usecols=["NPI", "EXCLTYPE", "EXCLDATE", "REINDATE", "WAIVERDATE"])
    d["NPI"] = d["NPI"].str.strip()
    d = d[d["NPI"].str.fullmatch(r"\d{10}") & (d["NPI"] != "0000000000")].copy()
    d["npi"] = d["NPI"].astype(np.int64)
    d["date"] = pd.to_datetime(d["EXCLDATE"], format="%Y%m%d", errors="coerce")
    # earliest reinstatement / waiver date when present (0 or blank = none)
    d["early_end"] = pd.concat([pd.to_datetime(d[c], format="%Y%m%d", errors="coerce") for c in ("REINDATE", "WAIVERDATE")],
                               axis=1).min(axis=1)
    d = d[d["date"].notna()]
    t = d["EXCLTYPE"].str.strip()
    fam = np.full(len(d), "other", dtype=object)
    for f, types in FAMILY_TYPES.items():
        fam[t.isin(types).to_numpy()] = f
    d["family"] = fam
    d["type"] = t.str.lower()
    return d[["npi", "date", "type", "family", "early_end"]].reset_index(drop=True)


def _year_npis(year):
    return pd.read_parquet(proc_path("features", year), columns=["npi"])["npi"].to_numpy()


def _fam_flags(npi, leie_rows, y):
    """(N, 4) int8 family flags from the given LEIE rows, restricted to positive rows."""
    out = np.zeros((len(npi), len(FAMILIES)), np.int8)
    for j, f in enumerate(FAMILIES):
        out[:, j] = np.isin(npi, leie_rows.loc[leie_rows["family"] == f, "npi"].to_numpy())
    return out * y[:, None].astype(np.int8)


def _end_year_by_npi(listed, p):
    """Rounded end year of the longest exclusion period per NPI (rows of the listed types only).
    End = start + minimum period of the type (null = permanent), or the reinstatement / waiver date when earlier;
    the end date is rounded to a year (month after June -> next year)."""
    per = {k.lower(): v for k, v in p["min_period_years"].items()}
    yrs = listed["type"].map(per)
    if yrs.isna().sum() and (~listed["type"].isin(per.keys())).any():
        raise KeyError("listed type without a minimum period: " + str(sorted(set(listed["type"]) - set(per))))
    start = listed["date"]
    end = pd.Series(pd.NaT, index=listed.index, dtype="datetime64[ns]")
    ok = yrs.notna()
    end[ok] = [s_ + pd.DateOffset(years=int(y_)) for s_, y_ in zip(start[ok], yrs[ok])]
    early = listed["early_end"]
    end = end.where(~(early.notna() & (end.isna() | (early < end))), early)
    ey = np.where(end.isna(), 9999, end.dt.year + (end.dt.month > 6).astype(int))
    return pd.Series(ey, index=listed.index).groupby(listed["npi"]).max()


def report_types(p, say):
    """Log the LEIE row and NPI counts per listed type and the minimum-period assumption."""
    leie = leie_table()
    for t in p["types"]:
        r = leie[leie["type"] == t.lower()]
        say(f"  type {t}: LEIE rows={len(r)} NPIs={r['npi'].nunique()} minimum period={p.get('min_period_years', {}).get(t.lower(), 'n/a')} years")
    absent = [t for t in p["types"] if not (leie["type"] == t.lower()).any()]
    say(f"  listed types present in this LEIE file: {len(p['types']) - len(absent)} of {len(p['types'])}"
        + (f" (no rows for {absent})" if absent else ""))
    if p["label_rule"] == "before_exclusion_end":
        say("  assumption: minimum period 0 years for 1128b4 and 1128b7 (OIG states no fixed minimum); end date = reinstatement or "
            "waiver date when earlier; end date rounded to a year (month after June -> next year); positive if data year < end year")


def afau_label_fn(year, p, say):
    """Prior-work style labels for one data year (see design_params.json, section 'afau')."""
    leie = leie_table()
    types = {t.lower() for t in p["types"]}
    in_list = leie["type"].isin(types)
    listed = leie[in_list]
    first_listed = listed.groupby("npi")["date"].min()
    other_npis = leie.loc[~in_list, "npi"].unique()
    jan1, dec31 = pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31)
    if p["label_rule"] not in ("before_exclusion", "ever", "before_exclusion_end"):
        raise ValueError(f"label_rule {p['label_rule']!r}")
    end_year = None
    if p["label_rule"] == "before_exclusion_end":
        end_year = _end_year_by_npi(listed, p)

    def fn(npi):
        fl = pd.Series(first_listed.reindex(npi).to_numpy())
        is_listed = fl.notna().to_numpy()
        prior = (fl < jan1 if p["include_exclusion_year"] else fl <= dec31).to_numpy()
        other_only = np.isin(npi, other_npis) & ~is_listed
        drop = np.zeros(len(npi), bool)
        if p["drop_prior_excluded"]:
            drop |= prior
        if p["drop_other_types"]:
            drop |= other_only
        if p["label_rule"] == "before_exclusion_end":
            # positive in every data year before the (rounded) end of the exclusion period, including years
            # before the exclusion started and years inside the period
            ey = end_year.reindex(npi).to_numpy()
            pos = is_listed & (year < np.nan_to_num(ey, nan=0.0))
        else:
            pos = (is_listed & ~prior) if p["label_rule"] == "before_exclusion" else is_listed
        pos &= ~drop
        say(f"  year {year}: rows={len(npi)} listed-type NPIs={int(is_listed.sum())} prior-excluded={int(prior.sum())} "
            f"other-type-only={int(other_only.sum())} dropped={int(drop.sum())} positives={int(pos.sum())}")
        return pos.astype(np.int8), ~drop, _fam_flags(npi, listed, pos)
    return fn


def rel_windows(years, p):
    """{year: (release date, window end)} from the release-aligned label parameters."""
    out = {}
    for y in years:
        if str(y) not in p["release_dates"]:
            raise KeyError(f"release_dates has no entry for {y}")
        r = pd.Timestamp(p["release_dates"][str(y)])
        out[y] = (r, r + pd.DateOffset(months=int(p["window_months"])))
    return out


def rel_label_fn(year, win, say):
    """Release-aligned labels: positive if first excluded in [release, window end); earlier ones dropped."""
    leie = leie_table()
    first = leie.groupby("npi")["date"].min()
    r, e = win
    inwin = leie[(leie["date"] >= r) & (leie["date"] < e)]

    def fn(npi):
        fa = pd.Series(first.reindex(npi).to_numpy())
        drop = (fa < r).to_numpy()
        pos = ((fa >= r) & (fa < e)).to_numpy()
        say(f"  year {year}: window [{r.date()}, {e.date()}) rows={len(npi)} dropped(before release)={int(drop.sum())} "
            f"positives={int(pos.sum())}")
        return pos.astype(np.int8), ~drop, _fam_flags(npi, inwin, pos)
    return fn


def _rel_positive_npis(year, win, say):
    npi = _year_npis(year)
    y, keep, _ = rel_label_fn(year, win, say)(npi)
    return npi[(y == 1) & keep]


def _drop_sensitive(part, names, spec, say):
    """Remove beneficiary race/ethnicity features and blind the state code (set to a constant).
    The meta arrays used for fairness summaries keep the real state."""
    pats = [s.lower() for s in design_params()["nosens"]["drop_column_patterns"]]
    drop = [i for i, c in enumerate(names) if any(s in c.lower() for s in pats)]
    keep = np.array([i for i in range(len(names)) if i not in set(drop)])
    part.X = np.ascontiguousarray(part.X[:, keep])
    si = spec["cat"].index("state_code")
    part.C = part.C.copy()
    part.C[:, si] = 0
    return [names[i] for i in drop]


def _pooled(design, p, smoke_neg, say):
    """Pool the data years for Afau / Agrp. Returns (Part, npi per row); the NPI array is used only to build the split."""
    parts, npis = [], []
    say(f"design {design}: pooled years {p['years']} label_rule={p['label_rule']} types={p['types']} "
        f"include_exclusion_year={p['include_exclusion_year']} drop_prior_excluded={p['drop_prior_excluded']} "
        f"drop_other_types={p['drop_other_types']} split={design_split(design, p)}")
    report_types(p, say)
    for y in p["years"]:
        pt = load_year(y, "ever", False, smoke_neg, label_fn=afau_label_fn(y, p, say))
        npis.append(_year_npis(y)[pt.idx])
        if y < KEY_BASE_YEAR or int(pt.idx.max()) >= KEY_STRIDE:
            raise ValueError(f"year {y}: row index key does not fit (stride {KEY_STRIDE})")
        pt.idx = ((y - KEY_BASE_YEAR) * KEY_STRIDE + pt.idx.astype(np.int64)).astype(np.int32)
        parts.append(pt)
        say(f"  year {y}: kept rows={len(pt)} positives={int(pt.y.sum())}")
    return concat(parts), np.concatenate(npis)


def design_split(design, p):
    return "npi_group" if design == "Agrp" else p["split"]



def make_design(design, cfg, smoke_neg=None, log=None):
    """Returns dict(train, val, test, info). Raises if the needed years are not processed."""
    def say(msg):
        log.info(msg) if log else print(msg)

    if design == "A":
        yr = cfg["design_A"]["year"]
        p = load_year(yr, "ever", drop=False, smoke_neg=smoke_neg)
        tr_i, te_i = train_test_split(np.arange(len(p)), test_size=0.2, stratify=p.y, random_state=SPLIT_SEED)
        tr_i, va_i = train_test_split(tr_i, test_size=0.1, stratify=p.y[tr_i], random_state=SPLIT_SEED)
        out = {"train": p.take(np.sort(tr_i)), "val": p.take(np.sort(va_i)), "test": p.take(np.sort(te_i))}
        info = {"train_years": [yr], "val": "stratified random 10% holdout of the training portion",
                "test": f"stratified random 20% of {yr}"}
    elif design in ("Afau", "Agrp"):
        p_ = design_params()["afau"]
        if design == "Agrp":
            p_ = {**p_, "split": "npi_group"}
        if p_["split"] not in ("random", "npi_group"):
            raise ValueError(f"split {p_['split']!r}")
        p, npi_row = _pooled(design, p_, smoke_neg, say)
        if p_["split"] == "random":
            tr_i, te_i = train_test_split(np.arange(len(p)), test_size=0.2, stratify=p.y, random_state=SPLIT_SEED)
            tr_i, va_i = train_test_split(tr_i, test_size=0.1, stratify=p.y[tr_i], random_state=SPLIT_SEED)
            how = "stratified random 20% of the pooled rows; validation = random 10% of the training rows"
        else:
            u, inv = np.unique(npi_row, return_inverse=True)
            ug = np.zeros(len(u), np.int8)
            np.maximum.at(ug, inv, p.y)
            tr_u, te_u = train_test_split(np.arange(len(u)), test_size=0.2, stratify=ug, random_state=SPLIT_SEED)
            tr_u, va_u = train_test_split(tr_u, test_size=0.1, stratify=ug[tr_u], random_state=SPLIT_SEED)
            side = np.zeros(len(u), np.int8)
            side[va_u], side[te_u] = 1, 2
            rs = side[inv]
            tr_i, va_i, te_i = (np.flatnonzero(rs == k) for k in (0, 1, 2))
            how = "stratified random 20% of prescribers (all their rows together); validation = 10% of training prescribers"
            say(f"design {design}: prescribers train/val/test = {len(tr_u)}/{len(va_u)}/{len(te_u)}")
        out = {"train": p.take(np.sort(tr_i)), "val": p.take(np.sort(va_i)), "test": p.take(np.sort(te_i))}
        info = {"train_years": p_["years"], "val": how, "test": how, "label_rule": p_["label_rule"],
                "types": p_["types"], "include_exclusion_year": p_["include_exclusion_year"],
                "drop_prior_excluded": p_["drop_prior_excluded"], "drop_other_types": p_["drop_other_types"],
                "split": p_["split"]}
    elif design in ("Brel", "Btrajrel"):
        d, pr = cfg["design_B"], design_params()["rel"]
        fs = "traj" if design == "Btrajrel" else "base"
        yrs = d["train"] + [d["val"], d["test"]]
        wins = rel_windows(yrs, pr)
        snap = pd.Timestamp(design_params()["leie_snapshot"])
        for y_, (r_, e_) in wins.items():
            say(f"design {design}: year {y_} release {r_.date()} window ends {e_.date()} (LEIE snapshot {snap.date()})")
        if wins[d["test"]][1] >= snap:
            raise ValueError(f"test window ends {wins[d['test']][1].date()} which is not before the LEIE snapshot {snap.date()}")
        lf = lambda y_: rel_label_fn(y_, wins[y_], say)
        train = concat([load_year(y_, "fut", True, smoke_neg, fs, label_fn=lf(y_)) for y_ in d["train"]])
        train_pos_npis = np.unique(np.concatenate([_rel_positive_npis(y_, wins[y_], say) for y_ in d["train"]]))
        val = load_year(d["val"], "fut", True, smoke_neg, fs, exclude_npis=train_pos_npis, label_fn=lf(d["val"]))
        test = load_year(d["test"], "fut", True, smoke_neg, fs, label_fn=lf(d["test"]),
                         flag_npis=_rel_positive_npis(d["val"], wins[d["val"]], say))
        out = {"train": train, "val": val, "test": test}
        info = {"train_years": d["train"], "val": d["val"], "test": d["test"], "feature_set": fs,
                "release_dates": {str(y_): str(w[0].date()) for y_, w in wins.items()},
                "window_months": int(pr["window_months"]), "leie_snapshot": str(snap.date()),
                "train_positive_rows": int(train.y.sum()), "train_unique_positive_npis": int(len(train_pos_npis)),
                "val_removed_rows_entity_overlap": val.stats["removed_rows"],
                "val_removed_positives_entity_overlap": val.stats["removed_positives"],
                "val_positives_after": int(val.y.sum()),
                "test_rows_excluded_in_sensitivity": int(test.sens.sum()),
                "test_positives_excluded_in_sensitivity": int((test.sens * test.y).sum())}
        say(f"design {design}: validation entity-disjoint: removed {info['val_removed_rows_entity_overlap']} rows "
            f"({info['val_removed_positives_entity_overlap']} positives); train unique positive NPIs "
            f"{info['train_unique_positive_npis']} (row-level positives {info['train_positive_rows']})")
    elif design in ("B", "Btraj", "Bnosens", "Btrajnosens"):
        d = cfg["design_B"]
        fs = "traj" if design.startswith("Btraj") else "base"
        parts = [load_year(y, "fut", True, smoke_neg, fs) for y in d["train"]]
        train = concat(parts)
        train_pos_npis = np.unique(np.concatenate([positive_npis(y) for y in d["train"]]))
        val = load_year(d["val"], "fut", True, smoke_neg, fs, exclude_npis=train_pos_npis)
        test = load_year(d["test"], "fut", True, smoke_neg, fs, flag_npis=positive_npis(d["val"]))
        out = {"train": train, "val": val, "test": test}
        info = {"train_years": d["train"], "val": d["val"], "test": d["test"], "feature_set": fs,
                "train_positive_rows": int(train.y.sum()), "train_unique_positive_npis": int(len(train_pos_npis)),
                "val_removed_rows_entity_overlap": val.stats["removed_rows"],
                "val_removed_positives_entity_overlap": val.stats["removed_positives"],
                "val_positives_after": int(val.y.sum()),
                "test_rows_excluded_in_sensitivity": int(test.sens.sum()),
                "test_positives_excluded_in_sensitivity": int((test.sens * test.y).sum())}
        say(f"design {design}: validation entity-disjoint: removed {info['val_removed_rows_entity_overlap']} rows "
            f"({info['val_removed_positives_entity_overlap']} positives); train unique positive NPIs "
            f"{info['train_unique_positive_npis']} (row-level positives {info['train_positive_rows']})")
    elif design == "Bi":  # interim: only some training years available
        d = cfg["design_Bi"]
        p = concat([load_year(y, "fut", True, smoke_neg) for y in d["train"]])
        tr_i, va_i = train_test_split(np.arange(len(p)), test_size=0.1, stratify=p.y, random_state=SPLIT_SEED)
        out = {"train": p.take(np.sort(tr_i)), "val": p.take(np.sort(va_i)),
               "test": load_year(d["test"], "fut", True, smoke_neg)}
        info = {"train_years": d["train"], "val": "random 10% holdout of train years (INTERIM)", "test": d["test"]}
    else:
        raise ValueError(design)
    if design.endswith("nosens"):
        spec = feature_spec()
        names = x_columns(spec) + (traj_spec() if fs == "traj" else [])
        for k in ("train", "val", "test"):
            dropped = _drop_sensitive(out[k], names, spec, say)
        info["dropped_columns"] = dropped
        info["state_blinded"] = True
        say(f"design {design}: dropped {len(dropped)} feature columns {dropped}; state_code set to a constant")
    for k in ("train", "val", "test"):
        say(f"design {design} {k}: n={len(out[k])} positives={int(out[k].y.sum())} ({100 * out[k].y.mean():.4f}%)")
    if design in ADDED_DESIGNS:
        n_all = sum(len(out[k]) for k in ("train", "val", "test"))
        n_pos = sum(int(out[k].y.sum()) for k in ("train", "val", "test"))
        say(f"design {design} total: n={n_all} positives={n_pos} ({100 * n_pos / n_all:.4f}%)")
    out["info"] = info
    return out
