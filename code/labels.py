"""Build exclusion labels per feature year from the OIG LEIE list.

Per feature year Y (rows aligned to features_Y.parquet):
  label_future : excluded in [Y+1-01-01, Y+2-12-31] and NOT excluded on/before Y-12-31
  dropped      : excluded on/before Y-12-31 (removed from the time-correct design)
  label_ever   : appears in LEIE at all (naive design)
  fam_<f>_fut  : label_future restricted to LEIE rows of family f (window rows only)
  fam_<f>_ever : any LEIE row of family f (naive design)
Families: fraud (1128a1,a3,b1,b7), cs (a4,b3), lic (b4), other (everything else).
Aggregate counts are written to results/label_counts.csv (no identifiers).
Works for any subset of years: python labels.py --years 2019 2022
"""
import argparse

import numpy as np
import pandas as pd

from common import FAMILIES, FAMILY_TYPES, LEIE, ROOT, get_logger, load_config, proc_path

WINDOW_YEARS = 2


def load_leie():
    d = pd.read_csv(LEIE, dtype=str, usecols=["NPI", "EXCLTYPE", "EXCLDATE"])
    d["NPI"] = d["NPI"].str.strip()
    d = d[d["NPI"].str.fullmatch(r"\d{10}") & (d["NPI"] != "0000000000")].copy()
    d["npi"] = d["NPI"].astype(np.int64)
    d["date"] = pd.to_datetime(d["EXCLDATE"], format="%Y%m%d", errors="coerce")
    d = d[d["date"].notna()]
    t = d["EXCLTYPE"].str.strip()
    fam = np.full(len(d), "other", dtype=object)
    for f, types in FAMILY_TYPES.items():
        fam[t.isin(types).to_numpy()] = f
    d["family"] = fam
    return d[["npi", "date", "family"]]


def labels_for_year(year, npis, leie):
    start, end = pd.Timestamp(year + 1, 1, 1), pd.Timestamp(year + WINDOW_YEARS, 12, 31)
    cut = pd.Timestamp(year, 12, 31)
    first = leie.groupby("npi")["date"].min()
    first = first.reindex(npis)
    lab = pd.DataFrame({"npi": npis})
    lab["label_ever"] = first.notna().to_numpy().astype(np.int8)
    lab["dropped"] = (first <= cut).fillna(False).to_numpy().astype(np.int8)
    win = leie[(leie["date"] >= start) & (leie["date"] <= end)]
    in_win = pd.Series(npis).isin(win["npi"]).to_numpy()
    lab["label_future"] = (in_win & (lab["dropped"].to_numpy() == 0)).astype(np.int8)
    for f in FAMILIES:
        ever = pd.Series(npis).isin(leie.loc[leie["family"] == f, "npi"]).to_numpy()
        fut = pd.Series(npis).isin(win.loc[win["family"] == f, "npi"]).to_numpy()
        lab[f"fam_{f}_ever"] = ever.astype(np.int8)
        lab[f"fam_{f}_fut"] = (fut & (lab["dropped"].to_numpy() == 0)).astype(np.int8)
    return lab


def design_counts(cfg, log):
    """Entity-level counts for design B (unique NPIs, overlaps between train / validation / test).
    Aggregates only; written to results/label_counts_designs.csv."""
    d = cfg["design_B"]
    years = d["train"] + [d["val"], d["test"]]
    if not all(proc_path("labels", y).exists() for y in years):
        log.warning("design counts skipped: labels missing for some of %s", years)
        return
    lab = {y: pd.read_parquet(proc_path("labels", y), columns=["npi", "label_future", "dropped"]) for y in years}
    pos = {y: set(l["npi"][l["label_future"] == 1]) for y, l in lab.items()}
    train_union = set().union(*[pos[y] for y in d["train"]])
    v, t = lab[d["val"]], lab[d["test"]]
    val_rows_removed = int(((v["dropped"] == 0) & v["npi"].isin(train_union)).sum())
    r = {"train_years": "+".join(map(str, d["train"])),
         "train_positive_rows": sum(len(pos[y]) for y in d["train"]),
         "train_unique_positive_npis": len(train_union),
         "val_year": d["val"], "val_positives": len(pos[d["val"]]),
         "val_positives_overlapping_train": len(pos[d["val"]] & train_union),
         "val_rows_removed_entity_disjoint": val_rows_removed,
         "val_positives_after_disjoint": len(pos[d["val"]] - train_union),
         "test_year": d["test"], "test_positives": len(pos[d["test"]]),
         "test_positives_overlapping_train": len(pos[d["test"]] & train_union),
         "test_positives_overlapping_val": len(pos[d["test"]] & pos[d["val"]])}
    pd.DataFrame([r]).to_csv(ROOT / "results" / "label_counts_designs.csv", index=False)
    log.info("design B entity counts: %s", r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*", default=[2019, 2020, 2021, 2022])
    a = ap.parse_args()
    log = get_logger("labels", ROOT / "results" / "logs" / "labels.log")
    leie = load_leie()
    log.info("LEIE rows with valid NPI: %d (%d unique NPIs)", len(leie), leie["npi"].nunique())
    rows = []
    for y in a.years:
        fp = proc_path("features", y)
        if not fp.exists():
            log.warning("%d: no processed features - skipped (run prepare_data.py)", y)
            continue
        npis = pd.read_parquet(fp, columns=["npi"])["npi"].to_numpy()
        lab = labels_for_year(y, npis, leie)
        lab.to_parquet(proc_path("labels", y), index=False)
        r = {"year": y, "n_rows": len(lab), "n_ever_in_leie": int(lab.label_ever.sum()),
             "n_dropped_prior_excl": int(lab.dropped.sum()),
             "n_positive_future": int(lab.label_future.sum())}
        for f in FAMILIES:
            r[f"fut_{f}"] = int(lab[f"fam_{f}_fut"].sum())
            r[f"ever_{f}"] = int(lab[f"fam_{f}_ever"].sum())
        r["prevalence_future"] = r["n_positive_future"] / (r["n_rows"] - r["n_dropped_prior_excl"])
        rows.append(r)
        log.info("%s", r)
    if rows:
        out = ROOT / "results" / "label_counts.csv"
        new = pd.DataFrame(rows)
        if out.exists():
            old = pd.read_csv(out)
            new = pd.concat([old[~old.year.isin(new.year)], new]).sort_values("year")
        out.parent.mkdir(parents=True, exist_ok=True)
        new.to_csv(out, index=False)
    design_counts(load_config(), log)


if __name__ == "__main__":
    main()
