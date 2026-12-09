"""Build per-year processed tables from the raw CMS Part B (Physician & Other Practitioners - by Provider) files.

Mirrors prepare_data.py (Part D) so the same models can run on the output:
  features_<y>.parquet   npi + num + z (peer z-score within provider type x year) + ind (missingness) + state/type/ruca
                         codes + rural + minority_q + year       (same layout as the Part D table)
  trajbase_<y>.parquet   compact per-year measures used as the prior-year reference (2018 is history only)
  traj_<y>.parquet       year-over-year features vs the same NPI's prior-year row (amendment 4)
  labels_<y>.parquet     built by labels.py functions (load_leie, labels_for_year): same 24-month window, same families
  feature_spec.json, traj_spec.json, catalog.json
Output folder: data/partb/prepared/ (never data/processed/, which belongs to Part D).
Individuals and organisations are both kept (as for Part D); `is_org` is a feature.
Names, street address and city are never read. NPI is kept only as a join key in the prepared parquet files.
Usage: python partb_prepare.py [--years 2018 2019 2020 2021 2022] [--skip-labels]
"""
import argparse
import json
import re
import time

import numpy as np
import pandas as pd

from common import FAMILIES, ROOT, DATA, get_logger
from labels import labels_for_year, load_leie
from prepare_data import encode, peer_z, sdiv

PB = DATA / "partb"
PB_PROC = PB / "prepared"
HISTORY_ONLY = {2018}


def pb_raw(year):
    return PB / f"partb_by_provider_{year}.csv"


def pb_path(kind, year):
    return PB_PROC / f"{kind}_{year}.parquet"


CC_BH = ["ADHD_OthCD", "Alcohol_Drug", "Tobacco", "Alz_NonAlzdem", "Anxiety", "Bipolar", "Mood", "Depress",
         "PD", "PTSD", "Schizo_OthPsy"]
CC_PH = ["Asthma", "Afib", "Cancer6", "CKD", "COPD", "Diabetes", "HF_NonIHD", "Hyperlipidemia", "Hypertension",
         "IschemicHeart", "Osteoporosis", "Parkinson", "Arthritis", "Stroke_TIA"]
CC_COLS = [f"Bene_CC_BH_{c}_Pct" for c in CC_BH] + [f"Bene_CC_PH_{c}_Pct" for c in CC_PH]  # version tag matched loosely

NUMERIC_RAW = (
    ["Tot_HCPCS_Cds", "Tot_Benes", "Tot_Srvcs", "Tot_Sbmtd_Chrg", "Tot_Mdcr_Alowd_Amt", "Tot_Mdcr_Pymt_Amt",
     "Tot_Mdcr_Stdzd_Amt"]
    + [f"{p}_{s}" for p in ("Drug", "Med") for s in
       ("Tot_HCPCS_Cds", "Tot_Benes", "Tot_Srvcs", "Sbmtd_Chrg", "Mdcr_Alowd_Amt", "Mdcr_Pymt_Amt", "Mdcr_Stdzd_Amt")]
    + ["Bene_Avg_Age", "Bene_Age_LT_65_Cnt", "Bene_Age_65_74_Cnt", "Bene_Age_75_84_Cnt", "Bene_Age_GT_84_Cnt",
       "Bene_Feml_Cnt", "Bene_Male_Cnt", "Bene_Race_Wht_Cnt", "Bene_Race_Black_Cnt", "Bene_Race_API_Cnt",
       "Bene_Race_Hspnc_Cnt", "Bene_Race_NatInd_Cnt", "Bene_Race_Othr_Cnt", "Bene_Dual_Cnt", "Bene_Ndual_Cnt",
       "Bene_Avg_Risk_Scre"]
    + CC_COLS)
CAT_RAW = ["Rndrng_NPI", "Rndrng_Prvdr_Ent_Cd", "Rndrng_Prvdr_State_Abrvtn", "Rndrng_Prvdr_RUCA", "Rndrng_Prvdr_Type",
           "Rndrng_Prvdr_Mdcr_Prtcptg_Ind"]
# one representative column per CMS suppression group -> missingness indicator
IND_SRC = {"drug": "Drug_Tot_Srvcs", "med": "Med_Tot_Srvcs", "age": "Bene_Age_LT_65_Cnt", "race": "Bene_Race_Wht_Cnt",
           "sex": "Bene_Feml_Cnt", "dual": "Bene_Dual_Cnt", "cc_bh": "Bene_CC_BH_Depress_Pct",
           "cc_ph": "Bene_CC_PH_Asthma_Pct"}


def _norm(c):
    """Lower-case alphanumerics; chronic-condition version tags (_V1_/_V2_) ignored."""
    return re.sub(r"[^a-z0-9]", "", re.sub(r"_v\d+_pct$", "_pct", c.lower()))


def resolve_columns(path, wanted):
    header = list(pd.read_csv(path, nrows=0).columns)
    if not header or header[0] != "Rndrng_NPI":
        raise ValueError(f"{path.name}: not a CMS Part B by-provider table (header starts with {header[:1]})")
    by_norm = {_norm(h): h for h in header}
    found, missing = {}, []
    for w in wanted:
        hit = by_norm.get(_norm(w))
        if hit is None:
            missing.append(w)
        else:
            found[hit] = w
    return found, missing


def read_raw(year, wanted, log):
    path = pb_raw(year)
    cmap, missing = resolve_columns(path, wanted)
    if missing:
        log.warning("%d: columns missing, filled with NaN: %s", year, missing)
    str_cols = {"Rndrng_Prvdr_Ent_Cd", "Rndrng_Prvdr_State_Abrvtn", "Rndrng_Prvdr_Type", "Rndrng_Prvdr_Mdcr_Prtcptg_Ind"}
    dtypes = {h: ("str" if w in str_cols else "float32") for h, w in cmap.items() if w != "Rndrng_NPI"}
    d = pd.read_csv(path, usecols=list(cmap), dtype=dtypes, low_memory=False).rename(columns=cmap)
    for m in missing:
        d[m] = np.float32(np.nan)
    d["Rndrng_NPI"] = pd.to_numeric(d["Rndrng_NPI"], errors="coerce")
    d = d[d["Rndrng_NPI"].notna()].reset_index(drop=True)
    if d["Rndrng_NPI"].duplicated().any():
        raise ValueError(f"{year}: duplicate NPI rows")
    return d


def build_features(d):
    """d: raw frame with canonical names. Returns (num_df, ind_df)."""
    f = {}
    L = lambda x: np.log1p(np.clip(x, 0, None)).astype(np.float32)
    g = lambda c: d[c].to_numpy()
    srv, benes, hc = g("Tot_Srvcs"), g("Tot_Benes"), g("Tot_HCPCS_Cds")
    chg, alw, pay, std = g("Tot_Sbmtd_Chrg"), g("Tot_Mdcr_Alowd_Amt"), g("Tot_Mdcr_Pymt_Amt"), g("Tot_Mdcr_Stdzd_Amt")
    f["log_tot_srvcs"], f["log_tot_benes"], f["log_tot_hcpcs"] = L(srv), L(benes), L(hc)
    f["log_tot_chrg"], f["log_tot_alowd"], f["log_tot_pymt"], f["log_tot_stdzd"] = L(chg), L(alw), L(pay), L(std)
    f["srvcs_per_bene"] = np.log1p(np.clip(sdiv(srv, benes), 0, None))
    f["srvcs_per_hcpcs"] = np.log1p(np.clip(sdiv(srv, hc), 0, None))
    f["log_chrg_per_srvc"], f["log_alowd_per_srvc"], f["log_pymt_per_srvc"] = L(sdiv(chg, srv)), L(sdiv(alw, srv)), L(sdiv(pay, srv))
    f["log_pymt_per_bene"] = L(sdiv(pay, benes))
    f["pymt_to_alowd"], f["alowd_to_chrg"], f["stdzd_to_alowd"] = sdiv(pay, alw), sdiv(alw, chg), sdiv(std, alw)
    for p, q in (("Drug", "drug"), ("Med", "med")):
        ps, pb, ph = g(f"{p}_Tot_Srvcs"), g(f"{p}_Tot_Benes"), g(f"{p}_Tot_HCPCS_Cds")
        pc, pa, pp = g(f"{p}_Sbmtd_Chrg"), g(f"{p}_Mdcr_Alowd_Amt"), g(f"{p}_Mdcr_Pymt_Amt")
        f[f"log_{q}_srvcs"], f[f"log_{q}_benes"], f[f"log_{q}_hcpcs"] = L(ps), L(pb), L(ph)
        f[f"log_{q}_alowd"], f[f"log_{q}_pymt"] = L(pa), L(pp)
        f[f"{q}_srvc_share"], f[f"{q}_chrg_share"] = sdiv(ps, srv), sdiv(pc, chg)
        f[f"{q}_alowd_share"], f[f"{q}_pymt_share"] = sdiv(pa, alw), sdiv(pp, pay)
        f[f"{q}_bene_share"], f[f"{q}_hcpcs_share"] = sdiv(pb, benes), sdiv(ph, hc)
        f[f"log_{q}_alowd_per_srvc"] = L(sdiv(pa, ps))
        f[f"{q}_alowd_to_chrg"] = sdiv(pa, pc)
    f["bene_avg_age"] = g("Bene_Avg_Age").astype(np.float32)
    f["bene_avg_risk"] = g("Bene_Avg_Risk_Scre").astype(np.float32)
    for c, n in [("Bene_Age_LT_65_Cnt", "age_lt65"), ("Bene_Age_65_74_Cnt", "age_65_74"),
                 ("Bene_Age_75_84_Cnt", "age_75_84"), ("Bene_Age_GT_84_Cnt", "age_gt84"),
                 ("Bene_Race_Wht_Cnt", "race_wht"), ("Bene_Race_Black_Cnt", "race_black"),
                 ("Bene_Race_API_Cnt", "race_api"), ("Bene_Race_Hspnc_Cnt", "race_hspnc"),
                 ("Bene_Race_NatInd_Cnt", "race_natind"), ("Bene_Race_Othr_Cnt", "race_othr")]:
        f[n + "_share"] = sdiv(g(c), benes)
    f["female_share"] = sdiv(g("Bene_Feml_Cnt"), g("Bene_Feml_Cnt") + g("Bene_Male_Cnt"))
    f["dual_share"] = sdiv(g("Bene_Dual_Cnt"), g("Bene_Dual_Cnt") + g("Bene_Ndual_Cnt"))
    for c in CC_COLS:
        key = re.sub(r"^Bene_CC_(BH|PH)_(.*?)(_V\d+)?_Pct$", lambda m: f"cc_{m.group(1).lower()}_{m.group(2).lower()}", c)
        f[key] = (g(c) / 100.0).astype(np.float32)
    f["is_org"] = (d["Rndrng_Prvdr_Ent_Cd"].astype(str).str.upper().to_numpy() == "O").astype(np.float32)
    f["mdcr_participating"] = (d["Rndrng_Prvdr_Mdcr_Prtcptg_Ind"].astype(str).str.upper().to_numpy() == "Y").astype(np.float32)
    num = pd.DataFrame(f)
    for c in num.columns:  # shares can exceed 1 slightly with rounding / suppression; keep but clip the extreme
        if c.endswith("_share") or c.endswith("_to_alowd") or c.endswith("_to_chrg"):
            num[c] = num[c].clip(0, 5)
    ind = pd.DataFrame({f"na_{k}": d[v].isna().to_numpy().astype(np.float32) for k, v in IND_SRC.items()})
    return num.astype(np.float32), ind


# ------------------------------------------------------------------ trajectory (year-over-year) features
TRAJ_RAW = ["Rndrng_NPI", "Tot_Srvcs", "Tot_Benes", "Tot_HCPCS_Cds", "Tot_Sbmtd_Chrg", "Tot_Mdcr_Alowd_Amt",
            "Tot_Mdcr_Pymt_Amt", "Drug_Tot_Srvcs", "Drug_Mdcr_Alowd_Amt", "Med_Tot_Srvcs"]
TRAJ_MEASURES = ["srvcs", "benes", "hcpcs", "chrg", "alowd", "pymt", "drug_srvcs", "drug_alowd", "med_srvcs",
                 "alowd_per_srvc", "drug_alowd_share"]


def process_trajbase(year, log):
    d = read_raw(year, TRAJ_RAW, log)
    g = lambda c: d[c].to_numpy()
    out = pd.DataFrame({
        "npi": d["Rndrng_NPI"].astype(np.int64).to_numpy(),
        "srvcs": g("Tot_Srvcs"), "benes": g("Tot_Benes"), "hcpcs": g("Tot_HCPCS_Cds"), "chrg": g("Tot_Sbmtd_Chrg"),
        "alowd": g("Tot_Mdcr_Alowd_Amt"), "pymt": g("Tot_Mdcr_Pymt_Amt"), "drug_srvcs": g("Drug_Tot_Srvcs"),
        "drug_alowd": g("Drug_Mdcr_Alowd_Amt"), "med_srvcs": g("Med_Tot_Srvcs"),
        "alowd_per_srvc": sdiv(g("Tot_Mdcr_Alowd_Amt"), g("Tot_Srvcs")),
        "drug_alowd_share": sdiv(g("Drug_Mdcr_Alowd_Amt"), g("Tot_Mdcr_Alowd_Amt"))})
    out.to_parquet(pb_path("trajbase", year), index=False)
    log.info("%d: trajectory base written (%d rows)", year, len(out))


def build_traj(year, log):
    """Same construction as prepare_data.build_traj: d_<m> = signed log1p(cur - prior), r_<m> = cur / prior
    (prior > 0) clipped to [0, 20], traj_new = 1 when the NPI has no prior-year row."""
    cur_p, prev_p = pb_path("trajbase", year), pb_path("trajbase", year - 1)
    if not cur_p.exists() or not prev_p.exists():
        log.warning("%d: trajectory skipped (need trajbase for %d and %d)", year, year, year - 1)
        return False
    npis = pd.read_parquet(pb_path("features", year), columns=["npi"])["npi"]
    cur = pd.read_parquet(cur_p).set_index("npi").reindex(npis)
    prev = pd.read_parquet(prev_p).set_index("npi").reindex(npis)
    present = pd.read_parquet(prev_p, columns=["npi"])["npi"]
    new = ~npis.isin(present).to_numpy()
    out = {}
    for m in TRAJ_MEASURES:
        c, p = cur[m].to_numpy(np.float32), prev[m].to_numpy(np.float32)
        diff = c - p
        out["d_" + m] = (np.sign(diff) * np.log1p(np.abs(diff))).astype(np.float32)
        out["r_" + m] = np.clip(sdiv(c, p), 0, 20)
    out["traj_new"] = new.astype(np.float32)
    df = pd.DataFrame(out)
    df.insert(0, "npi", npis.to_numpy())
    df.to_parquet(pb_path("traj", year), index=False)
    spec = [c for c in df.columns if c != "npi"]
    (PB_PROC / "traj_spec.json").write_text(json.dumps(spec), encoding="utf-8")
    log.info("%d: trajectory features written (%d cols, %.1f%% rows new vs prior year)", year, len(spec), 100 * new.mean())
    return True


def load_catalog():
    p = PB_PROC / "catalog.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"state": [], "type": []}


def process_year(year, log):
    t0 = time.time()
    d = read_raw(year, NUMERIC_RAW + CAT_RAW, log)
    n_raw = len(d)
    log.info("%d: read %d rows in %.0fs", year, n_raw, time.time() - t0)
    cat = load_catalog()
    state = d["Rndrng_Prvdr_State_Abrvtn"].fillna("UNK").str.strip().str.upper()
    ptype = d["Rndrng_Prvdr_Type"].fillna("Unknown").str.strip()
    state_code = encode(state.to_numpy(), cat["state"])
    type_code = encode(ptype.to_numpy(), cat["type"])
    PB_PROC.mkdir(parents=True, exist_ok=True)
    (PB_PROC / "catalog.json").write_text(json.dumps(cat, indent=0), encoding="utf-8")
    ruca = pd.to_numeric(d["Rndrng_Prvdr_RUCA"], errors="coerce").to_numpy()
    prim = np.where(np.isfinite(ruca) & (ruca >= 1) & (ruca < 11), np.floor(np.nan_to_num(ruca)), 0).astype(np.int16)
    rural = np.where(prim == 0, -1, (prim >= 4).astype(int)).astype(np.int8)
    num, ind = build_features(d)
    z = peer_z(num, type_code)
    nonwht = (1 - num["race_wht_share"]).where(num["race_wht_share"].notna())
    q = pd.qcut(nonwht.rank(method="first"), 4, labels=False) + 1
    minority_q = q.fillna(0).astype(np.int8)
    out = pd.concat([num, z, ind], axis=1)
    out.insert(0, "npi", d["Rndrng_NPI"].astype(np.int64).to_numpy())
    out["state_code"], out["type_code"], out["ruca_code"] = state_code, type_code, prim
    out["rural"], out["minority_q"] = rural, minority_q.to_numpy()
    out["year"] = np.int16(year)
    out.to_parquet(pb_path("features", year), index=False)
    spec = {"num": list(num.columns), "z": list(z.columns), "ind": list(ind.columns),
            "cat": ["state_code", "type_code", "ruca_code"], "meta": ["rural", "minority_q"]}
    (PB_PROC / "feature_spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    log.info("%d: wrote features (%d rows x %d cols, %.0fs total)", year, len(out), out.shape[1], time.time() - t0)
    return n_raw


def build_labels(years, log):
    """Labels via labels.py (same window and exclusion-type families); written next to the Part B features."""
    leie = load_leie()
    rows = []
    for y in years:
        if not pb_path("features", y).exists():
            log.warning("%d: no Part B features, labels skipped", y)
            continue
        npis = pd.read_parquet(pb_path("features", y), columns=["npi"])["npi"].to_numpy()
        lab = labels_for_year(y, npis, leie)
        lab.to_parquet(pb_path("labels", y), index=False)
        r = {"year": y, "n_rows": len(lab), "n_ever_in_leie": int(lab.label_ever.sum()),
             "n_dropped_prior_excl": int(lab.dropped.sum()), "n_positive_future": int(lab.label_future.sum())}
        for f in FAMILIES:
            r[f"fut_{f}"] = int(lab[f"fam_{f}_fut"].sum())
            r[f"ever_{f}"] = int(lab[f"fam_{f}_ever"].sum())
        r["prevalence_future"] = r["n_positive_future"] / (r["n_rows"] - r["n_dropped_prior_excl"])
        rows.append(r)
        log.info("%s", r)
    if rows:
        out = ROOT / "results" / "partb_checks" / "label_counts_partb.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        new = pd.DataFrame(rows)
        if out.exists():
            old = pd.read_csv(out)
            new = pd.concat([old[~old.year.isin(new.year)], new]).sort_values("year")
        new.to_csv(out, index=False)


# ------------------------------------------------------------------ column dictionary
DESC_EXACT = {
    "log_tot_srvcs": "log(1+ total services)", "log_tot_benes": "log(1+ total beneficiaries)",
    "log_tot_hcpcs": "log(1+ distinct HCPCS codes billed)", "log_tot_chrg": "log(1+ total submitted charges, USD)",
    "log_tot_alowd": "log(1+ total Medicare allowed amount, USD)", "log_tot_pymt": "log(1+ total Medicare payment, USD)",
    "log_tot_stdzd": "log(1+ total Medicare standardized payment, USD)",
    "srvcs_per_bene": "log(1+ services per beneficiary)", "srvcs_per_hcpcs": "log(1+ services per distinct HCPCS code)",
    "log_chrg_per_srvc": "log(1+ submitted charge per service)", "log_alowd_per_srvc": "log(1+ allowed amount per service)",
    "log_pymt_per_srvc": "log(1+ Medicare payment per service)", "log_pymt_per_bene": "log(1+ Medicare payment per beneficiary)",
    "pymt_to_alowd": "Medicare payment / allowed amount", "alowd_to_chrg": "allowed amount / submitted charges",
    "stdzd_to_alowd": "standardized payment / allowed amount",
    "bene_avg_age": "mean beneficiary age", "bene_avg_risk": "mean HCC risk score of beneficiaries",
    "female_share": "female beneficiaries / (female + male)", "dual_share": "dual-eligible / (dual + non-dual)",
    "is_org": "1 = organisation (entity code O), 0 = individual", "mdcr_participating": "1 = participates in Medicare (indicator Y)",
}
DESC_PREFIX = [
    ("log_drug_", "drug (Part B-administered drug) subset, log(1+ x): "), ("log_med_", "medical-service subset, log(1+ x): "),
    ("drug_", "drug subset, ratio to the provider total: "), ("med_", "medical-service subset, ratio to the provider total: "),
    ("cc_bh_", "share of beneficiaries with this behavioural-health chronic condition: "),
    ("cc_ph_", "share of beneficiaries with this physical-health chronic condition: "),
    ("na_", "1 = the CMS suppression group of this field is missing (suppressed or not applicable)"),
]


def describe(c):
    if c in DESC_EXACT:
        return DESC_EXACT[c]
    if c.startswith("z_"):
        return "peer z-score of `" + c[2:] + "` within provider type x year (clipped to +-10; pooled fallback when the type has < 30 members)"
    if c.endswith("_share") and c.split("_")[0] in ("age", "race"):
        return "beneficiary mix: share of beneficiaries in this group"
    if c.startswith("d_"):
        return "year-over-year: signed log1p(current - prior-year) of " + c[2:]
    if c.startswith("r_"):
        return "year-over-year: current / prior-year of " + c[2:] + ", clipped to [0, 20]"
    if c == "traj_new":
        return "1 = NPI has no row in the prior year"
    for p, t in DESC_PREFIX:
        if c.startswith(p):
            return t + c[len(p):]
    return ""


def write_columns_md():
    spec = json.loads((PB_PROC / "feature_spec.json").read_text(encoding="utf-8"))
    tspec = json.loads((PB_PROC / "traj_spec.json").read_text(encoding="utf-8")) if (PB_PROC / "traj_spec.json").exists() else []
    lines = ["# Part B prepared tables: column dictionary", "",
             "Folder `data/partb/prepared/`. Same layout as `data/processed/` for Part D. Rows: one per NPI per year "
             "(individuals and organisations; `is_org` separates them). Suppressed or missing cells stay NaN; `na_*` "
             "columns flag the CMS suppression group. Not features: `npi` (join key only), names, addresses.", "",
             "## Files", "",
             "| File | Content |", "|---|---|",
             "| `features_<y>.parquet` | `npi`, num, z, ind, state_code, type_code, ruca_code, rural, minority_q, year (y = 2019-2022) |",
             "| `labels_<y>.parquet` | from `labels.py`: label_ever, dropped, label_future, fam_<f>_ever, fam_<f>_fut (f = fraud, cs, lic, other) |",
             "| `traj_<y>.parquet` | `npi` + year-over-year features vs prior year (2019 uses DY2018) |",
             "| `trajbase_<y>.parquet` | compact prior-year reference measures (y = 2018-2022) |",
             "| `feature_spec.json`, `traj_spec.json`, `catalog.json` | feature groups; trajectory columns; state and provider-type code lists (code = index + 1, 0 = unknown) |", ""]
    for title, cols in [("num (base features, model input)", spec["num"]), ("z (peer z-scores, model input)", spec["z"]),
                        ("ind (missingness indicators, model input)", spec["ind"]),
                        ("cat (embedded categoricals)", spec["cat"]), ("meta (fairness only, not model input)", spec["meta"]),
                        ("trajectory (Btraj arm only)", tspec)]:
        lines += [f"## {title}", "", "| Column | Description |", "|---|---|"]
        for c in cols:
            d = {"state_code": "state of the practice location (catalog.json)", "type_code": "provider type (catalog.json)",
                 "ruca_code": "primary RUCA code 1-10 (0 = unknown)", "rural": "1 = RUCA >= 4, 0 = urban, -1 = unknown",
                 "minority_q": "quartile of non-white beneficiary share (0 = unknown)"}.get(c) or describe(c)
            lines.append(f"| `{c}` | {d} |")
        lines.append("")
    (PB_PROC / "columns.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*", default=[2018, 2019, 2020, 2021, 2022])
    ap.add_argument("--skip-labels", action="store_true")
    a = ap.parse_args()
    PB_PROC.mkdir(parents=True, exist_ok=True)
    log = get_logger("partb_prepare", PB_PROC / "partb_prepare.log")
    ok, rows = [], {}
    for y in a.years:
        p = pb_raw(y)
        if not p.exists() or p.stat().st_size < 100_000_000:
            log.warning("%d: raw file missing or incomplete (%s) - skipped", y, p.name)
            continue
        ok.append(y)
        if y in HISTORY_ONLY:
            continue
        try:
            rows[y] = process_year(y, log)
        except Exception as e:
            log.error("%d: failed: %s", y, e)
    for y in ok:
        try:
            process_trajbase(y, log)
        except Exception as e:
            log.error("%d: trajectory base failed: %s", y, e)
    for y in ok:
        if y not in HISTORY_ONLY and pb_path("features", y).exists():
            try:
                build_traj(y, log)
            except Exception as e:
                log.error("%d: trajectory features failed: %s", y, e)
    if not a.skip_labels:
        build_labels([y for y in ok if y not in HISTORY_ONLY], log)
    if (PB_PROC / "feature_spec.json").exists():
        write_columns_md()
    log.info("row counts per year: %s", rows)


if __name__ == "__main__":
    main()
