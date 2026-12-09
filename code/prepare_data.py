"""Build per-year processed feature tables from the raw CMS Part D by-provider files.

* Only needed columns are read: names, street address and city are never loaded.
* NPI is kept only as a join key (data/processed/*.parquet), never written to results.
* Suppressed / missing cells stay NaN and get a per-group missingness indicator.
* Peer-normalised (z-score within prescriber type x year) copies of all numeric features.
Works for any subset of years: python prepare_data.py --years 2019 2022
"""
import argparse
import json
import re
import time

import numpy as np
import pandas as pd

from common import PROC, RAW, get_logger, proc_path, raw_path

NUMERIC_RAW = [
    "Tot_Clms", "Tot_30day_Fills", "Tot_Drug_Cst", "Tot_Day_Suply", "Tot_Benes",
    "GE65_Tot_Clms", "GE65_Tot_Drug_Cst", "Brnd_Tot_Clms", "Brnd_Tot_Drug_Cst",
    "Gnrc_Tot_Clms", "Gnrc_Tot_Drug_Cst", "Othr_Tot_Clms", "Othr_Tot_Drug_Cst",
    "MAPD_Tot_Clms", "PDP_Tot_Clms", "LIS_Tot_Clms", "LIS_Drug_Cst", "NonLIS_Tot_Clms",
    "Opioid_Tot_Clms", "Opioid_Tot_Drug_Cst", "Opioid_Tot_Suply", "Opioid_Tot_Benes",
    "Opioid_Prscrbr_Rate", "Opioid_LA_Tot_Clms", "Opioid_LA_Prscrbr_Rate",
    "Antbtc_Tot_Clms", "Antbtc_Tot_Drug_Cst", "Antpsyct_GE65_Tot_Clms",
    "Bene_Avg_Age", "Bene_Age_LT_65_Cnt", "Bene_Age_65_74_Cnt", "Bene_Age_75_84_Cnt",
    "Bene_Age_GT_84_Cnt", "Bene_Feml_Cnt", "Bene_Male_Cnt", "Bene_Race_Wht_Cnt",
    "Bene_Race_Black_Cnt", "Bene_Race_Api_Cnt", "Bene_Race_Hspnc_Cnt",
    "Bene_Race_Natind_Cnt", "Bene_Race_Othr_Cnt", "Bene_Dual_Cnt", "Bene_Ndual_Cnt",
    "Bene_Avg_Risk_Scre",
]
CAT_RAW = ["Prscrbr_NPI", "Prscrbr_Ent_Cd", "Prscrbr_State_Abrvtn", "Prscrbr_RUCA", "Prscrbr_Type"]
# Alternative spellings seen across CMS release years (normalised: lower case, alnum only)
ALIASES = {
    "Prscrbr_State_Abrvtn": ["prscrbrstateabrvtn", "prscrbrstate"],
    "Prscrbr_Type": ["prscrbrtype", "prscrbrspecialty"],
    "Tot_Day_Suply": ["totdaysuply", "totdaysupply"],
    "Bene_Avg_Risk_Scre": ["beneavgriskscre", "beneavgriskscore"],
    "Opioid_Tot_Suply": ["opioidtotsuply", "opioidtotsupply"],
}
# One representative column per CMS suppression group -> missingness indicator
IND_SRC = {
    "ge65": "GE65_Tot_Clms", "brnd": "Brnd_Tot_Clms", "gnrc": "Gnrc_Tot_Clms",
    "othr": "Othr_Tot_Clms", "mapd": "MAPD_Tot_Clms", "pdp": "PDP_Tot_Clms",
    "lis": "LIS_Tot_Clms", "nonlis": "NonLIS_Tot_Clms", "opioid": "Opioid_Tot_Clms",
    "opioid_la": "Opioid_LA_Tot_Clms", "antbtc": "Antbtc_Tot_Clms",
    "antpsy": "Antpsyct_GE65_Tot_Clms", "benes": "Tot_Benes",
    "age_cnt": "Bene_Age_65_74_Cnt", "sex_cnt": "Bene_Feml_Cnt",
    "race_cnt": "Bene_Race_Wht_Cnt", "dual_cnt": "Bene_Dual_Cnt",
}


def _norm(c):
    return re.sub(r"[^a-z0-9]", "", c.lower())


def resolve_columns(path, wanted, strict=True):
    header = list(pd.read_csv(path, nrows=0).columns)
    if not header or not header[0].lower().startswith("prscrbr"):
        raise ValueError(f"{path.name}: not a CMS Part D table (header starts with {header[:1]})")
    by_norm = {_norm(h): h for h in header}
    found, missing = {}, []
    for w in wanted:
        keys = [_norm(w)] + ALIASES.get(w, [])
        hit = next((by_norm[k] for k in keys if k in by_norm), None)
        if hit is None:
            missing.append(w)
        else:
            found[hit] = w
    if missing and strict:
        raise ValueError(f"{path.name}: missing columns {missing}")
    return (found, missing) if not strict else found


def sdiv(a, b):
    b = np.where(b > 0, b, np.nan)
    return (a / b).astype(np.float32)


def build_features(d):
    """d: raw frame with canonical names. Returns (num_df, ind_df)."""
    f = {}
    L = lambda x: np.log1p(np.clip(x, 0, None)).astype(np.float32)
    for c in ["Tot_Clms", "Tot_30day_Fills", "Tot_Drug_Cst", "Tot_Day_Suply", "Tot_Benes"]:
        f["log_" + c.lower()] = L(d[c].to_numpy())
    clm, cst, fills, days, benes = (d[c].to_numpy() for c in
                                    ["Tot_Clms", "Tot_Drug_Cst", "Tot_30day_Fills", "Tot_Day_Suply", "Tot_Benes"])
    f["log_cost_per_claim"] = L(sdiv(cst, clm))
    f["log_cost_per_fill"] = L(sdiv(cst, fills))
    f["log_cost_per_bene"] = L(sdiv(cst, benes))
    f["claims_per_bene"] = np.log1p(np.clip(sdiv(clm, benes), 0, None))
    f["fills_per_claim"] = sdiv(fills, clm)
    f["days_per_claim"] = sdiv(days, clm)
    g = lambda c: d[c].to_numpy()
    f["ge65_clm_share"] = sdiv(g("GE65_Tot_Clms"), clm)
    f["ge65_cost_share"] = sdiv(g("GE65_Tot_Drug_Cst"), cst)
    for k in ["Brnd", "Gnrc", "Othr"]:
        f[f"{k.lower()}_clm_share"] = sdiv(g(f"{k}_Tot_Clms"), clm)
        f[f"{k.lower()}_cost_share"] = sdiv(g(f"{k}_Tot_Drug_Cst"), cst)
    f["log_brnd_cost_per_clm"] = L(sdiv(g("Brnd_Tot_Drug_Cst"), g("Brnd_Tot_Clms")))
    f["log_gnrc_cost_per_clm"] = L(sdiv(g("Gnrc_Tot_Drug_Cst"), g("Gnrc_Tot_Clms")))
    f["mapd_clm_share"] = sdiv(g("MAPD_Tot_Clms"), clm)
    f["pdp_clm_share"] = sdiv(g("PDP_Tot_Clms"), clm)
    f["lis_clm_share"] = sdiv(g("LIS_Tot_Clms"), clm)
    f["nonlis_clm_share"] = sdiv(g("NonLIS_Tot_Clms"), clm)
    f["lis_cost_share"] = sdiv(g("LIS_Drug_Cst"), cst)
    f["opioid_clm_share"] = sdiv(g("Opioid_Tot_Clms"), clm)
    f["opioid_cost_share"] = sdiv(g("Opioid_Tot_Drug_Cst"), cst)
    f["opioid_days_per_clm"] = sdiv(g("Opioid_Tot_Suply"), g("Opioid_Tot_Clms"))
    f["opioid_clms_per_bene"] = np.log1p(np.clip(sdiv(g("Opioid_Tot_Clms"), g("Opioid_Tot_Benes")), 0, None))
    f["opioid_rate"] = g("Opioid_Prscrbr_Rate").astype(np.float32)
    f["opioid_la_rate"] = g("Opioid_LA_Prscrbr_Rate").astype(np.float32)
    f["opioid_la_of_opioid"] = sdiv(g("Opioid_LA_Tot_Clms"), g("Opioid_Tot_Clms"))
    f["antbtc_clm_share"] = sdiv(g("Antbtc_Tot_Clms"), clm)
    f["log_antbtc_cost_per_clm"] = L(sdiv(g("Antbtc_Tot_Drug_Cst"), g("Antbtc_Tot_Clms")))
    f["antpsy_share_ge65"] = sdiv(g("Antpsyct_GE65_Tot_Clms"), g("GE65_Tot_Clms"))
    f["bene_avg_age"] = g("Bene_Avg_Age").astype(np.float32)
    f["bene_avg_risk"] = g("Bene_Avg_Risk_Scre").astype(np.float32)
    for c, n in [("Bene_Age_LT_65_Cnt", "age_lt65"), ("Bene_Age_65_74_Cnt", "age_65_74"),
                 ("Bene_Age_75_84_Cnt", "age_75_84"), ("Bene_Age_GT_84_Cnt", "age_gt84"),
                 ("Bene_Race_Wht_Cnt", "race_wht"), ("Bene_Race_Black_Cnt", "race_black"),
                 ("Bene_Race_Api_Cnt", "race_api"), ("Bene_Race_Hspnc_Cnt", "race_hspnc"),
                 ("Bene_Race_Natind_Cnt", "race_natind"), ("Bene_Race_Othr_Cnt", "race_othr")]:
        f[n + "_share"] = sdiv(g(c), benes)
    f["female_share"] = sdiv(g("Bene_Feml_Cnt"), g("Bene_Feml_Cnt") + g("Bene_Male_Cnt"))
    f["dual_share"] = sdiv(g("Bene_Dual_Cnt"), g("Bene_Dual_Cnt") + g("Bene_Ndual_Cnt"))
    f["is_org"] = (d["Prscrbr_Ent_Cd"].astype(str).str.upper().to_numpy() == "O").astype(np.float32)
    num = pd.DataFrame(f)
    # shares can exceed 1 slightly with CMS rounding/suppression; keep but clip the extreme
    for c in num.columns:
        if c.endswith("_share") or c.endswith("share_ge65"):
            num[c] = num[c].clip(0, 5)
    ind = pd.DataFrame({f"na_{k}": d[v].isna().to_numpy().astype(np.float32) for k, v in IND_SRC.items()})
    return num.astype(np.float32), ind


def peer_z(num, type_codes, min_n=30):
    """z-score within prescriber type; pooled-year fallback for small/degenerate groups."""
    out = {}
    key = pd.Series(type_codes)
    for c in num.columns:
        x = num[c]
        gb = x.groupby(key)
        mu, sd, n = gb.transform("mean"), gb.transform("std"), gb.transform("count")
        pm, ps = x.mean(), x.std()
        bad = (n < min_n) | ~(sd > 1e-9)
        mu = mu.where(~bad, pm)
        sd = sd.where(~bad, ps if ps > 1e-9 else 1.0)
        out["z_" + c] = ((x - mu) / sd).clip(-10, 10).astype(np.float32)
    return pd.DataFrame(out)



# ------------------------------------------------------------------ trajectory (year-over-year) features
HISTORY_ONLY = {2018}  # years only used as the "prior year" of 2019 rows (no features, no labels)
TRAJ_RAW = ["Prscrbr_NPI", "Tot_Clms", "Tot_30day_Fills", "Tot_Drug_Cst", "Tot_Day_Suply", "Tot_Benes",
            "Brnd_Tot_Drug_Cst", "Opioid_Tot_Clms", "Opioid_Prscrbr_Rate", "Opioid_LA_Tot_Clms",
            "Opioid_LA_Prscrbr_Rate", "Antpsyct_GE65_Tot_Clms"]
TRAJ_MEASURES = ["clms", "fills", "cost", "days", "benes", "brnd_cost_share", "opioid_clms", "opioid_rate",
                 "opioid_la_clms", "opioid_la_rate", "antpsy_clms"]


def process_trajbase(year, log):
    """Compact per-year table (npi + raw measures) used as the prior-year reference."""
    path = raw_path(year)
    cmap, missing = resolve_columns(path, TRAJ_RAW, strict=False)
    if missing:
        log.warning("%d: columns missing for trajectory base, filled with NaN: %s", year, missing)
    dtypes = {h: "float32" for h, w in cmap.items() if w != "Prscrbr_NPI"}
    d = pd.read_csv(path, usecols=list(cmap), dtype=dtypes, low_memory=False).rename(columns=cmap)
    for m in missing:
        d[m] = np.float32(np.nan)
    d["Prscrbr_NPI"] = pd.to_numeric(d["Prscrbr_NPI"], errors="coerce")
    d = d[d["Prscrbr_NPI"].notna()]
    out = pd.DataFrame({
        "npi": d["Prscrbr_NPI"].astype(np.int64).to_numpy(),
        "clms": d["Tot_Clms"].to_numpy(), "fills": d["Tot_30day_Fills"].to_numpy(),
        "cost": d["Tot_Drug_Cst"].to_numpy(), "days": d["Tot_Day_Suply"].to_numpy(),
        "benes": d["Tot_Benes"].to_numpy(),
        "brnd_cost_share": sdiv(d["Brnd_Tot_Drug_Cst"].to_numpy(), d["Tot_Drug_Cst"].to_numpy()),
        "opioid_clms": d["Opioid_Tot_Clms"].to_numpy(), "opioid_rate": d["Opioid_Prscrbr_Rate"].to_numpy(),
        "opioid_la_clms": d["Opioid_LA_Tot_Clms"].to_numpy(), "opioid_la_rate": d["Opioid_LA_Prscrbr_Rate"].to_numpy(),
        "antpsy_clms": d["Antpsyct_GE65_Tot_Clms"].to_numpy()})
    if out["npi"].duplicated().any():
        raise ValueError(f"{year}: duplicate NPI rows")
    out.to_parquet(proc_path("trajbase", year), index=False)
    log.info("%d: trajectory base written (%d rows)", year, len(out))


def build_traj(year, log):
    """Year-over-year features for each row of features_<year> from the same NPI's prior-year row.
    d_<m>: signed log1p of (current - prior); r_<m>: current / prior (prior > 0), clipped to [0, 20];
    traj_new: 1 if the NPI has no prior-year row. All NaN where either value is missing."""
    cur_p, prev_p = proc_path("trajbase", year), proc_path("trajbase", year - 1)
    if not cur_p.exists() or not prev_p.exists():
        log.warning("%d: trajectory skipped (need trajbase for %d and %d)", year, year, year - 1)
        return False
    npis = pd.read_parquet(proc_path("features", year), columns=["npi"])["npi"]
    cur = pd.read_parquet(cur_p).set_index("npi").reindex(npis)
    prev = pd.read_parquet(prev_p).set_index("npi").reindex(npis)
    present = pd.read_parquet(prev_p, columns=["npi"])["npi"]
    new = ~npis.isin(present).to_numpy()
    out, cols = {}, []
    for m in TRAJ_MEASURES:
        c, p = cur[m].to_numpy(np.float32), prev[m].to_numpy(np.float32)
        diff = c - p
        out["d_" + m] = (np.sign(diff) * np.log1p(np.abs(diff))).astype(np.float32)
        out["r_" + m] = np.clip(sdiv(c, p), 0, 20)
    out["traj_new"] = new.astype(np.float32)
    df = pd.DataFrame(out)
    df.insert(0, "npi", npis.to_numpy())
    df.to_parquet(proc_path("traj", year), index=False)
    spec = [c for c in df.columns if c != "npi"]
    (PROC / "traj_spec.json").write_text(json.dumps(spec), encoding="utf-8")
    log.info("%d: trajectory features written (%d cols, %.1f%% rows new vs prior year)", year, len(spec), 100 * new.mean())
    return True


def load_catalog():
    p = PROC / "catalog.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"state": [], "type": []}


def encode(values, cat_list):
    """Append-only category codes (0 = unknown)."""
    for v in pd.unique(values):
        if v not in cat_list:
            cat_list.append(v)
    lut = {v: i + 1 for i, v in enumerate(cat_list)}
    return np.array([lut[v] for v in values], dtype=np.int16)


def process_year(year, log):
    path = raw_path(year)
    t0 = time.time()
    wanted = NUMERIC_RAW + CAT_RAW
    cmap = resolve_columns(path, wanted)
    dtypes = {h: "float32" for h, w in cmap.items() if w in NUMERIC_RAW}
    dtypes.update({h: "str" for h, w in cmap.items() if w in ("Prscrbr_Ent_Cd", "Prscrbr_State_Abrvtn", "Prscrbr_Type")})
    d = pd.read_csv(path, usecols=list(cmap), dtype=dtypes, low_memory=False).rename(columns=cmap)
    d["Prscrbr_NPI"] = pd.to_numeric(d["Prscrbr_NPI"], errors="coerce")
    d = d[d["Prscrbr_NPI"].notna()].reset_index(drop=True)
    n_raw = len(d)
    if d["Prscrbr_NPI"].duplicated().any():
        raise ValueError(f"{year}: duplicate NPI rows")
    log.info("%d: read %d rows in %.0fs", year, n_raw, time.time() - t0)

    cat = load_catalog()
    state = d["Prscrbr_State_Abrvtn"].fillna("UNK").str.strip().str.upper()
    ptype = d["Prscrbr_Type"].fillna("Unknown").str.strip()
    state_code = encode(state.to_numpy(), cat["state"])
    type_code = encode(ptype.to_numpy(), cat["type"])
    (PROC / "catalog.json").write_text(json.dumps(cat, indent=0), encoding="utf-8")

    ruca = pd.to_numeric(d["Prscrbr_RUCA"], errors="coerce").to_numpy()
    prim = np.where(np.isfinite(ruca) & (ruca >= 1) & (ruca < 11), np.floor(np.nan_to_num(ruca)), 0).astype(np.int16)
    rural = np.where(prim == 0, -1, (prim >= 4).astype(int)).astype(np.int8)

    num, ind = build_features(d)
    z = peer_z(num, type_code)
    # minority-serving quartile: non-white share of beneficiaries (0 = unknown)
    nonwht = (1 - num["race_wht_share"]).where(num["race_wht_share"].notna())
    q = pd.qcut(nonwht.rank(method="first"), 4, labels=False) + 1
    minority_q = q.fillna(0).astype(np.int8)

    out = pd.concat([num, z, ind], axis=1)
    out.insert(0, "npi", d["Prscrbr_NPI"].astype(np.int64).to_numpy())
    out["state_code"], out["type_code"], out["ruca_code"] = state_code, type_code, prim
    out["rural"], out["minority_q"] = rural, minority_q.to_numpy()
    out["year"] = np.int16(year)
    PROC.mkdir(parents=True, exist_ok=True)
    out.to_parquet(proc_path("features", year), index=False)
    spec = {"num": list(num.columns), "z": list(z.columns), "ind": list(ind.columns),
            "cat": ["state_code", "type_code", "ruca_code"], "meta": ["rural", "minority_q"]}
    (PROC / "feature_spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    log.info("%d: wrote features (%d rows x %d cols, %.0fs total)", year, len(out), out.shape[1], time.time() - t0)
    return n_raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*", default=[2018, 2019, 2020, 2021, 2022])
    ap.add_argument("--traj-only", action="store_true", help="skip base features; only trajectory tables")
    a = ap.parse_args()
    log = get_logger("prepare", PROC / "prepare_data.log")
    rows = {}
    ok = []
    for y in a.years:
        p = raw_path(y)
        if not p.exists() or p.stat().st_size < 100_000_000:
            log.warning("%d: raw file missing or incomplete (%s) - skipped", y, p.name)
            continue
        ok.append(y)
        if a.traj_only or y in HISTORY_ONLY:
            continue
        try:
            rows[y] = process_year(y, log)
        except Exception as e:  # keep going for other years
            log.error("%d: failed: %s", y, e)
    for y in ok:
        try:
            process_trajbase(y, log)
        except Exception as e:
            log.error("%d: trajectory base failed: %s", y, e)
    for y in ok:
        if y not in HISTORY_ONLY and proc_path("features", y).exists():
            try:
                build_traj(y, log)
            except Exception as e:
                log.error("%d: trajectory features failed: %s", y, e)
    log.info("row counts per year (base features): %s", rows)


if __name__ == "__main__":
    main()
