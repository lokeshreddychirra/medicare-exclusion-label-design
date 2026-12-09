"""Write the LaTeX tables to manuscript/tables/ from the saved results.

  python make_tables.py [--root DIR] [--partb-root DIR] ...      (options in resultsio.py)

Each table file holds one booktabs tabular (no float, no caption, no vertical rules); the manuscript wraps it in a
table environment. A companion <name>_note.tex holds the table note (plain text, may use \\num). Values are formatted
with the helpers in resultsio.py, the same ones make_numbers.py uses. Intervals and paired tests come from the shared
bootstrap files only. A table whose inputs are missing is skipped with a warning.
"""
import json
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resultsio as rio
from resultsio import (BASELINES, CODE, DESIGN_LABEL, FAMILIES, FAMILY_LABEL, MODEL_LABEL, MODELS, TABDIR, f1, f2, f3,
                       fauprc, fcount, fp, fpct, fpct3, fsmall, load_summaries, metric_row, cal_row, ok, paired_row, run_stats,
                       value_ci, warn, wilson, esc)

PRE = "\\begingroup\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
POST = "\\endgroup\n"
PRE2 = "\\begingroup\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"


def br(v, lo, hi, fmt):
    return f"{fmt(v)} [{fmt(lo)}, {fmt(hi)}]" if ok(v, lo, hi) else (fmt(v) if ok(v) else "--")


def bold(s, on):
    return f"\\textbf{{{s}}}" if on else s


def write(name, text, note=None):
    TABDIR.mkdir(parents=True, exist_ok=True)
    (TABDIR / name).write_text(rio.us(text), encoding="utf-8")
    if note:
        (TABDIR / (name[:-4] + "_note.tex")).write_text(rio.us(note).strip() + "\n", encoding="utf-8")
    print("wrote", name)


def sdfmt(v, sd, fmt):
    return f"{fmt(v)} ({fmt(sd)})" if ok(v, sd) else (fmt(v) if ok(v) else "--")


# ----------------------------------------------------------------------------- Table 1
def tab_cohort(ds, name):
    S = load_summaries(ds)
    lab = S["labels"]
    if lab is None:
        warn(f"{name}: no label counts")
        return
    role = {2019: "Training", 2020: "Training", 2021: "Validation", 2022: "Test"}
    rows = []
    for _, r in lab.iterrows():
        y = int(r["year"])
        rows.append(" & ".join([str(y), fcount(r["n_rows"]), fcount(r["n_dropped_prior_excl"]), fcount(r["n_positive_future"])]
                               + [fcount(r[f"fut_{f}"]) for f in FAMILIES] + [role.get(y, "")]) + r" \\")
    tot = lab[["n_rows", "n_dropped_prior_excl", "n_positive_future"] + [f"fut_{f}" for f in FAMILIES]].sum()
    txt = (PRE + "\\begin{tabular}{rrrrrrrrl}\n\\toprule\n"
           " & & & \\multicolumn{5}{c}{Positives (excluded in the next 24 months)} & \\\\\n\\cmidrule(lr){4-8}\n"
           "Feature year & Prescribers & Already excluded & All & Fraud & Controlled & Licence & Other & Role \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\midrule\n"
           + " & ".join(["Total", fcount(tot["n_rows"]), fcount(tot["n_dropped_prior_excl"]), fcount(tot["n_positive_future"])]
                        + [fcount(tot[f"fut_{f}"]) for f in FAMILIES] + [""]) + " \\\\\n\\bottomrule\n\\end{tabular}\n" + POST)
    write(name, txt, "Positives are prescribers first excluded in the 24 months after the feature year. Fraud, controlled and licence are the "
                     "exclusion-type families of the paper grouping; a prescriber with several exclusion types can count in more than one family.")


# ----------------------------------------------------------------------------- Table 2 / S2
MAIN_COLS = [("auprc", "AUPRC", fauprc, True), ("lift", "AUPRC lift", f1, True), ("auroc", "AUROC", f3, True),
             ("p500", "P@500 (\\%)", fpct, True), ("r500", "R@500 (\\%)", fpct, True)]
NOTE_MAIN = ("Values are means over seeds with 95\\% CIs in brackets (1,000 bootstrap resamples of test prescribers with one set of "
             "weights shared by all models and designs). AUPRC, area under the precision-recall curve (primary metric); AUPRC lift, "
             "AUPRC divided by the test prevalence; AUROC, area under the receiver operating characteristic curve; P@500 and R@500, "
             "precision and recall among the 500 highest-scored prescribers, in percent. Bold marks the best printed value in each "
             "design.")


def model_rows(S, d, models, cols, extra_cell=None):
    have = {m: metric_row(S, d, m) for m in models}
    models = [m for m in models if have[m] is not None]
    best = {}
    for met, _, fmt, _ in cols:
        vals = {m: float(fmt(value_ci(have[m], met)[0]).replace("$-$", "-")) for m in models if ok(value_ci(have[m], met)[0])}
        tgt = max(vals.values()) if vals else None
        best[met] = {m for m, v in vals.items() if v == tgt}
    lines = []
    for m in models:
        cells = []
        for met, _, fmt, _ in cols:
            v, lo, hi = value_ci(have[m], met)
            if met in ("p500", "r500", "p100", "r100", "p1000", "r1000"):
                cells.append(bold(br(v, lo, hi, fpct), m in best[met]))
            else:
                cells.append(bold(br(v, lo, hi, fmt), m in best[met]))
        if extra_cell:
            cells += extra_cell(m)
        lines.append(" & ".join([MODEL_LABEL[m]] + cells) + " \\\\")
    return lines


def tab_main(ds, name, designs=("A", "B", "Btraj")):
    S = load_summaries(ds)
    if S["metrics"] is None:
        warn(f"{name}: no summary for {ds}")
        return
    cols = MAIN_COLS
    blocks = []
    for d in designs:
        pool = MODELS if d != "Brel" else ["lightgbm"]
        if d in ("Btraj", "Brel", "Btrajrel"):
            pool = [m for m in MODELS if m in ("lightgbm", "resnet")]
        rows = model_rows(S, d, pool, cols)
        if not rows:
            warn(f"{name}: design {d} not available")
            continue
        blocks.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\textit{{{DESIGN_LABEL[d]}}}}} \\\\\n" + "\n".join(rows))
    if not blocks:
        return
    hdr = " & ".join(["Model"] + [c[1] for c in cols]) + " \\\\\n"
    txt = (PRE2 + "\\begin{tabular}{lccccc}\n\\toprule\n" + hdr + "\\midrule\n" + "\n\\midrule\n".join(blocks) +
           "\n\\bottomrule\n\\end{tabular}\n" + POST)
    write(name, txt, NOTE_MAIN)


# ----------------------------------------------------------------------------- label designs
SPLIT_TXT = {"Afau": "Random rows, 2019--2022 pooled", "Agrp": "Random prescribers, 2019--2022 pooled",
             "A": "Random rows, 2022 only", "B": "Train 2019--2020, test 2022", "Btraj": "Train 2019--2020, test 2022",
             "Brel": "Train 2019--2020, test 2022", "Btrajrel": "Train 2019--2020, test 2022"}
LABEL_TXT = {"Afau": "Excluded, data year before exclusion end", "Agrp": "Excluded, data year before exclusion end",
             "A": "Ever listed (any date)", "B": "Excluded in next 24 months", "Brel": "Excluded in 24 months after release"}


def tab_label_designs(name, ds="partd", designs=("Afau", "Agrp", "A", "B", "Brel")):
    S = load_summaries(ds)
    if S["metrics"] is None:
        warn(f"{name}: no summary")
        return
    cols = [("auroc", f3), ("auprc", fauprc), ("lift", f1)]
    rows = []
    for d in designs:
        r = metric_row(S, d, "lightgbm")
        if r is None:
            warn(f"{name}: design {d} (LightGBM) not available")
            continue
        cells = [br(*value_ci(r, met), fmt) for met, fmt in cols]
        rows.append(" & ".join([DESIGN_LABEL[d], LABEL_TXT.get(d, ""), SPLIT_TXT.get(d, ""), fcount(r["n_test"]), fcount(r["n_pos_test"]),
                                fpct3(100 * r["prevalence_mean"])] + cells) + " \\\\")
    if not rows:
        return
    txt = (PRE2 + "\\begin{tabular}{p{3.0cm}p{3.2cm}p{3.0cm}rrrccc}\n\\toprule\n"
           "Label design & Positive label & Split & Test prescribers & Test positives & Prevalence (\\%) & AUROC & AUPRC & AUPRC lift \\\\\n"
           "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n" + POST)
    write(name, txt, "LightGBM, mean over seeds with 95\\% CIs in brackets (shared-weight bootstrap). The test set differs between "
                      "designs, so the prevalence column shows what each design counts as positive. Prior-work label: positive if the data year falls "
                      "before the end of the minimum exclusion period (rule of the Florida Atlantic University studies, rebuilt from their published "
                      "descriptions). AUPRC lift, AUPRC divided by prevalence. AUROC, area under the ROC curve; AUPRC, area under the precision-recall curve.")


# ----------------------------------------------------------------------------- exclusion types
def statute(code):
    m = re.match(r"^1128([ab])(\d+)$", code)
    if m:
        return f"\\S1128({m.group(1)})({m.group(2)})"
    if code == "1128Aa":
        return "\\S1128A(a)"
    m = re.match(r"^1128c3(G)(i+)$", code, flags=re.I)
    if m:
        return f"\\S1128(c)(3)(G)({m.group(2).lower()})"
    return "\\S" + esc(code)


def cnt(v):
    return fcount(v) if ok(v) else "1--10"


def tab_types(name, ds="partd"):
    e = rio.extra_csv(ds, "exclusion_types.csv")
    if e is None:
        warn(f"{name}: no exclusion_types.csv")
        return
    gj = json.loads((CODE / "family_groupings.json").read_text(encoding="utf-8"))
    fau = {c.lower() for c in gj["alt_fraud"]}
    tot = e[e.type == "TOTAL_POSITIVES"]
    t = e[e.type != "TOTAL_POSITIVES"].copy()
    t["_s"] = t.n_B_test.fillna(0)
    t = t.sort_values("_s", ascending=False, kind="stable")
    fam = {"fraud": "Fraud-related", "cs": "Controlled substance", "lic": "Licence", "other": "Other"}
    rows = []
    for r in t.itertuples():
        desc = re.sub(r"^(mandatory|permissive): ", "", str(r.description))
        rows.append(" & ".join([statute(r.type), esc(desc[0].upper() + desc[1:]), str(r.mandatory).capitalize(), cnt(r.n_A_test),
                                cnt(r.n_B_train), cnt(r.n_B_val), cnt(r.n_B_test), fam.get(r.paper_family, esc(r.paper_family)),
                                "Yes" if r.type.lower() in fau else "No"]) + " \\\\")
    if len(tot):
        x = tot.iloc[0]
        rows.append("\\midrule")
        rows.append(" & ".join(["Prescribers with a positive label", "", "", fcount(x.n_A_test), fcount(x.n_B_train), fcount(x.n_B_val),
                                fcount(x.n_B_test), "", ""]) + " \\\\")
    txt = (PRE2 + "\\begin{tabular}{p{1.9cm}p{4.9cm}lrrrrp{2.4cm}c}\n\\toprule\n"
           " & & & \\multicolumn{4}{c}{Positives by design} & \\multicolumn{2}{c}{Family under grouping} \\\\\n"
           "\\cmidrule(lr){4-7}\\cmidrule(lr){8-9}\n"
           "Statute & Description & Basis & A & B train & B val & B test & Paper & FAU-style fraud \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n" + POST)
    write(name, txt, "Counts of prescribers excluded under each section of the Social Security Act (LEIE exclusion type); a prescriber with "
                      "several types counts once per type, so columns do not add up to the last row. Counts of 1 to 10 are not shown (``1--10''). "
                      "Basis: mandatory sections are 1128(a) and 1128(c)(3)(G); permissive sections are 1128(b). A, single-year ever-excluded design; "
                      "B train, validation (val) and test, time-correct design with feature years 2019--2020, 2021 and 2022. Paper: family used "
                      "in the main analysis. FAU-style fraud: the fraud set of the Florida Atlantic University studies.")


# ----------------------------------------------------------------------------- baselines vs models
def tab_baselines(name, ds="partd"):
    S = load_summaries(ds)
    if S["metrics"] is None or not any(S["metrics"].model.isin(BASELINES)):
        warn(f"{name}: no baseline runs")
        return
    cols = [("auprc", "AUPRC", fauprc, True), ("lift", "AUPRC lift", f1, True), ("auroc", "AUROC", f3, True),
            ("p500", "P@500 (\\%)", fpct, True), ("r500", "R@500 (\\%)", fpct, True)]

    def diff_cells(m):
        out = []
        for met, fmt in (("auroc", f3), ("auprc", fauprc)):
            r = paired_row(S, ("B", m), ("B", "lightgbm"), met) if m != "lightgbm" else None
            out.append(f"{br(r['diff'], r['lo'], r['hi'], fmt)}" if r is not None else "--")
        r = paired_row(S, ("B", m), ("B", "lightgbm"), "auroc") if m != "lightgbm" else None
        out.append(fp(r["p"]) if r is not None else "--")
        return out

    models = BASELINES + MODELS
    rows = model_rows(S, "B", models, cols, diff_cells)
    # separate baselines from models with a rule
    nb = sum(1 for m in BASELINES if metric_row(S, "B", m) is not None)
    if 0 < nb < len(rows):
        rows.insert(nb, "\\midrule")
    hdr = " & ".join(["Method"] + [c[1] for c in cols] + ["AUROC minus LightGBM", "AUPRC minus LightGBM", "$p$ (AUROC)"]) + " \\\\\n"
    txt = (PRE2 + "\\begin{tabular}{lcccccccc}\n\\toprule\n" + hdr + "\\midrule\n" + "\n".join(rows) +
           "\n\\bottomrule\n\\end{tabular}\n" + POST)
    write(name, txt, "Design B (time-correct). Values are means over seeds with 95\\% CIs in brackets; baselines are not trained and use one run. "
                      "Specialty-state exclusion rate: training exclusion rate of the prescriber's specialty and state. Total claims: total Part D claims. "
                      "Opioid rate (peer z-score): the opioid prescribing rate standardised within specialty and year. Year-over-year claim drop: "
                      "negative of the claim ratio to the prior year. The last three columns give paired differences against LightGBM "
                      "(method minus LightGBM, shared-weight bootstrap, two-sided $p$ without multiplicity adjustment; exploratory). "
                      "AUPRC, area under the precision-recall curve; AUROC, area under the ROC curve; P@500 and R@500, precision and recall in the top 500.")


# ----------------------------------------------------------------------------- calibration
def tab_calibration(name, ds="partd"):
    S = load_summaries(ds)
    if S["cal"] is None or S["cal"].empty:
        warn(f"{name}: no calibration_extras.csv")
        return
    p1 = lambda x: f"{100 * x:.1f}"
    blocks = []
    for d in ("A", "B", "Btraj"):
        rows = []
        for m in MODELS:
            c = cal_row(S, d, m)
            if c is None:
                continue
            cell = lambda col, fmt: br(c[f"{col}_mean"], c.get(f"{col}_ci_lo", np.nan), c.get(f"{col}_ci_hi", np.nan), fmt)
            rows.append(" & ".join([MODEL_LABEL[m], cell("citl_ratio", f2), f2(c["cal_slope_mean"]), f2(c["cal_intercept_mean"]),
                                    cell("bss", fsmall), cell("top500_obs", p1), cell("top500_pred", p1)]) + " \\\\")
        if rows:
            blocks.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{DESIGN_LABEL[d]}}}}} \\\\\n" + "\n".join(rows))
    if not blocks:
        return
    txt = (PRE2 + "\\begin{tabular}{lcccccc}\n\\toprule\n"
           "Model & Predicted / observed & Slope & Intercept & Brier skill score & Top-500 observed (\\%) & Top-500 predicted (\\%) \\\\\n\\midrule\n"
           + "\n\\midrule\n".join(blocks) + "\n\\bottomrule\n\\end{tabular}\n" + POST)
    write(name, txt, "Mean over seeds with 95\\% CIs in brackets where the shared bootstrap provides them. Predicted / observed, mean predicted risk divided by "
                      "the observed positive rate (1 is calibrated in the large). Slope and intercept: logistic recalibration of the outcome on the "
                      "log-odds of the score (point estimates; 1 and 0 are ideal). A Brier skill score of 0 equals a constant prediction of the base rate; "
                      "values below 0 are worse. Top-500: observed positive rate and mean predicted risk among the 500 highest-scored prescribers.")


# ----------------------------------------------------------------------------- family performance and time to exclusion
def tab_family_perf(name, ds="partd", design="B"):
    t = rio.extra_csv(ds, "time_to_exclusion.csv")
    if t is None:
        return
    sub = t[(t.design == design) & t.subgroup.str.startswith("family_")]
    if sub.empty:
        return
    npos = sub.drop_duplicates("subgroup").set_index("subgroup")["n_pos"]
    rows = ["Positives & " + " & ".join(fcount(npos.get(f"family_{f}", 0)) for f in FAMILIES) + " \\\\", "\\midrule"]
    for m in BASELINES + MODELS:
        cells = []
        for f in FAMILIES:
            r = sub[(sub.model == m) & (sub.subgroup == f"family_{f}")]
            cells.append(sdfmt(r.iloc[0]["auroc_mean"], r.iloc[0]["auroc_sd"], f3) if len(r) and ok(r.iloc[0]["auroc_mean"]) else "--")
        if any(c != "--" for c in cells):
            rows.append(" & ".join([MODEL_LABEL[m]] + cells) + " \\\\")
    txt = (PRE + "\\begin{tabular}{lcccc}\n\\toprule\nModel & " + " & ".join(FAMILY_LABEL[f] for f in FAMILIES) +
           " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n" + POST)
    write(name, txt, "AUROC of each model on positives of one exclusion-type family against all negatives (design B test year); mean over seeds with the "
                      "SD over seeds in parentheses. These are not confidence intervals: the shared bootstrap does not cover family subsets, and "
                      "with 11 to 140 positives per family the sampling uncertainty is much larger than the seed SD. A prescriber can sit in "
                      "several families, so counts overlap. AUROC, area under the ROC curve.")


def tab_tte(name, ds="partd", design="B"):
    t = rio.extra_csv(ds, "time_to_exclusion.csv")
    if t is None:
        return
    sub = t[(t.design == design) & t.subgroup.isin(["excl_2023", "excl_2024"])]
    if sub.empty:
        return
    npos = sub.drop_duplicates("subgroup").set_index("subgroup")["n_pos"]
    rows = []
    for m in BASELINES + MODELS:
        cells = []
        for col, fmt in (("auroc", f3), ("rfull@1000", fpct)):
            for sg in ("excl_2023", "excl_2024"):
                r = sub[(sub.model == m) & (sub.subgroup == sg)]
                if len(r) and ok(r.iloc[0].get(f"{col}_mean")):
                    cells.append(sdfmt(r.iloc[0][f"{col}_mean"], r.iloc[0][f"{col}_sd"], fmt) if col == "auroc" else fmt(r.iloc[0][f"{col}_mean"]))
                else:
                    cells.append("--")
        if any(c != "--" for c in cells):
            rows.append(" & ".join([MODEL_LABEL[m]] + cells) + " \\\\")
    hdr = (" & \\multicolumn{2}{c}{AUROC} & \\multicolumn{2}{c}{Caught in top 1,000 (\\%)} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
           f"Model & {fcount(npos.get('excl_2023', 0))} excluded in 2023 & {fcount(npos.get('excl_2024', 0))} excluded in 2024 & "
           f"{fcount(npos.get('excl_2023', 0))} excluded in 2023 & {fcount(npos.get('excl_2024', 0))} excluded in 2024 \\\\\n")
    txt = PRE + "\\begin{tabular}{lcccc}\n\\toprule\n" + hdr + "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n" + POST
    write(name, txt, "Design B test positives split by the year of first exclusion (feature year 2022; label window 2023--2024). AUROC: each subgroup against all "
                      "negatives, mean over seeds with SD over seeds in parentheses (not a CI). Caught in top 1,000: share of the subgroup's positives among the "
                      "1,000 highest-scored prescribers of the full test ranking. AUROC, area under the ROC curve.")


# ----------------------------------------------------------------------------- fairness
def tab_fairness(name, ds="partd", k=500, models=("lightgbm",)):
    g = rio.extra_csv(ds, "fairness_groupwise.csv")
    if g is None:
        return
    g = g[(g.seed.astype(str) == "mean") & (g.k == k)]
    blocks = []
    titles = {"rurality": "Rurality (RUCA)", "type": "Prescriber type, highest flag-to-base ratio", "state": "State, highest flag-to-base ratio"}
    for design in ("B", "Btraj"):
        for m in models:
            s = g[(g.design == design) & (g.model == m)]
            if s.empty:
                continue
            lines = [f"\\multicolumn{{8}}{{l}}{{\\textbf{{{esc(DESIGN_LABEL[design])}, {esc(MODEL_LABEL[m])}}}}} \\\\"]
            for gv in ("rurality", "type", "state"):
                x = s[s.group_var == gv]
                if gv != "rurality":
                    x = x[(x.n_flag >= 11) & x.n_flag.notna()]
                    x = x.sort_values("ratio", ascending=False).head(6)
                else:
                    x = x[~x.group.isin(["unknown", "RUCA unknown"])].sort_values("group")
                if x.empty:
                    continue
                lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{titles[gv]}}}}} \\\\")
                for r in x.itertuples():
                    prec = f"{100 * r.precision:.1f} [{100 * wilson(round(r.n_tp), round(r.n_flag))[0]:.1f}, {100 * wilson(round(r.n_tp), round(r.n_flag))[1]:.1f}]" \
                        if ok(r.precision, r.n_tp, r.n_flag) and r.n_flag >= 11 else "--"
                    rec = fpct(r.recall) if ok(r.recall) else "--"
                    fpr = f"{1e4 * r.fpr:.1f}" if ok(r.fpr) else "--"
                    nflag = f"{r.n_flag:.1f}" if ok(r.n_flag) and r.n_flag >= 11 else "$<$11"
                    lines.append(" & ".join([esc(r.group), fcount(r.n_base), nflag, f"{r.ratio:.1f}" if ok(r.ratio) else "--",
                                             fcount(r.n_pos) if ok(r.n_pos) else "$<$11", prec, rec, fpr]) + " \\\\")
            blocks.append("\n".join(lines))
    if not blocks:
        return
    txt = (PRE2 + "\\begin{tabular}{lrrrrccc}\n\\toprule\n"
           f"Group & Prescribers & Flagged (top {k}) & Flag / base ratio & Positives & Precision (\\%) [95\\% CI] & Recall (\\%) & FPR per 10,000 \\\\\n\\midrule\n"
           + "\n\\midrule\n".join(blocks) + "\n\\bottomrule\n\\end{tabular}\n" + POST)
    write(name, txt, f"Counts are means over seeds. Flagged: prescribers of the group among the {k} highest-scored; flag / base ratio: the group's share of "
                      "flags divided by its share of all test prescribers. Precision: flagged prescribers who were later excluded; recall: positives of the group "
                      "caught in the top list; FPR: flagged non-positives per 10,000 non-positives in the group. Counts of 1 to 10 are suppressed ($<$11), and a dash marks a value that would reveal one. "
                      "Precision intervals are Wilson intervals from the seed-mean counts and ignore seed variation. FPR, false-positive rate.")


# ----------------------------------------------------------------------------- tuning
PARAM_NAMES = {"learning_rate": "learning rate", "num_leaves": "leaves", "min_child_samples": "min. child samples",
               "feature_fraction": "feature fraction", "lambda_l2": "L2", "min_boost_round": "min. trees", "hidden": "hidden layers",
               "dropout": "dropout", "lr": "learning rate", "weight_decay": "weight decay", "width": "width", "blocks": "blocks",
               "d_token": "token size", "n_layers": "layers", "d_ff": "feed-forward"}


def _v(x):
    if isinstance(x, list):
        return "-".join(str(i) for i in x)
    return f"{x:g}" if isinstance(x, float) else str(x)


def tab_tuning(name):
    tdir = Path(rio.CFG["tuning"])
    files = sorted(tdir.glob("*__t*.json")) if tdir.exists() else []
    spf = CODE / "tune_space.json"
    if not files or not spf.exists():
        warn(f"{name}: no tuning trials or search space")
        return
    space = json.loads(spf.read_text(encoding="utf-8"))
    trials = {}
    for p in files:
        j = json.loads(p.read_text(encoding="utf-8"))
        trials.setdefault(j["family"], []).append(j)
    cfgp = CODE / "config_v3.json"
    chosen_cfg = json.loads(cfgp.read_text(encoding="utf-8")).get("tuning", {}).get("chosen", {}) if cfgp.exists() else {}
    names = {"lightgbm": "LightGBM", "mlp": "MLP", "resnet": "ResNet-MLP", "ft": "FT-Transformer"}
    rows = []
    for fam in ("lightgbm", "mlp", "resnet", "ft"):
        if fam not in trials:
            continue
        ts = sorted(trials[fam], key=lambda j: int(j["trial"].split("__t")[1]))
        best = max(ts, key=lambda j: j["val_auroc"])
        if fam in chosen_cfg:
            best = next((j for j in ts if j["trial"] == chosen_cfg[fam]["trial"]), best)
        sp = "; ".join(f"{PARAM_NAMES.get(k, k)} {{{', '.join(_v(x) for x in v)}}}" for k, v in space[fam].items())
        ch = "; ".join(f"{PARAM_NAMES.get(k, k)} {_v(v)}" for k, v in best["params"].items() if k in space[fam] or k == "d_ff")
        rows.append(" & ".join([names[fam], esc(sp), esc(ch), str(len(ts)), f3(ts[0]["val_auroc"]),
                                f3(best["val_auroc"]) + (" (default)" if best["trial"].endswith("__t0") else "")]) + " \\\\")
    lr = json.loads((CODE / "config_v2.json").read_text(encoding="utf-8")).get("logreg", {})
    rows.append(" & ".join(["Logistic regression", esc(f"C {{{', '.join(str(c) for c in lr.get('C_grid', []))}}} (grid, not randomised)"), "chosen on validation per run",
                            "--", "--", "--"]) + " \\\\")
    txt = ("\\begingroup\\footnotesize\n\\begin{tabular}{@{}p{2.1cm}p{5.6cm}p{3.7cm}rcc@{}}\n\\toprule\n"
           "Model & Search space & Chosen configuration & Trials & Validation AUROC, default & Validation AUROC, chosen \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\endgroup\n")
    write(name, txt, f"Equal tuning budget: {space['n_trials']} configurations per family (configuration 0 is the earlier default, the rest drawn at random from the "
                      "space fixed before the search). Selection on design B, seed 0, validation AUROC; deep models use all validation positives and a fixed "
                      "random subsample of the validation negatives. The test year was never scored during the search. Braces list the values searched. "
                      "AUROC, area under the ROC curve.")


# ----------------------------------------------------------------------------- Part B
def tab_partb(name):
    S = load_summaries("partb")
    if S["metrics"] is None:
        # keep the \\input in the supplement valid until Part B results exist
        write(name, PRE2 + "\\begin{tabular}{l}\n\\toprule\nPart B results not yet available \\\\\n\\bottomrule\n\\end{tabular}\n" + POST,
              "Part B replication results are produced by the same pipeline once the Part B runs finish.")
        return
    tab_main("partb", name, designs=("A", "B", "Btraj", "Brel"))


def main():
    rio.configure()
    jobs = [(tab_cohort, ("partd", "tab1_cohort.tex")), (tab_main, ("partd", "tab2_main.tex")),
            (tab_label_designs, ("tab_label_designs.tex",)), (tab_types, ("tab3_exclusion_types.tex",)),
            (tab_baselines, ("tab_baselines.tex",)), (tab_calibration, ("tabS5_calibration.tex",)),
            (tab_fairness, ("tabS3_fairness.tex",)), (tab_tuning, ("tabS1_tuning.tex",)),
            (tab_family_perf, ("tabS6_family_perf.tex",)), (tab_tte, ("tabS7_time_to_exclusion.tex",)),
            (tab_partb, ("tabS2_partb.tex",))]
    if rio.DATASETS["partb"]["labels"] is not None and Path(rio.DATASETS["partb"]["labels"]).exists():
        jobs.append((tab_cohort, ("partb", "tabS4_cohort_partb.tex")))
    for fn, args in jobs:
        try:
            fn(*args)
        except Exception as e:  # keep going: one missing input must not stop the other tables
            warn(f"{args[-1]} failed: {e!r}")
            traceback.print_exc(limit=3)


if __name__ == "__main__":
    main()
