"""Make the manuscript figures from the saved results (vector PDF + 300-dpi PNG in figures/).

  python make_figures.py [--root DIR] [--partb-root DIR] ... [fig1 fig3 ...]     # no names = all figures

Numbers that appear in titles or annotations are read from the same keys that make_numbers.py writes (build_keys),
so the figures and the text cannot disagree. Intervals and paired tests come only from the shared bootstrap files.
Per-prescriber score files are used only to draw top-k curves and calibration bins; no identifier is read or drawn.
Figures whose inputs are missing are skipped with a warning. figures_manifest.md lists each figure's panels.
"""
import json
import shutil
import sys
import textwrap
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resultsio as rio
import figstyle as fs
from figstyle import BASE_GREY, COL, DCOL, LS, MK, OI, ROLE, W_FULL, panel, save
from resultsio import (BASELINES, DEEP, DESIGN_LABEL, FAMILIES, FAMILY_LABEL, FIGDIR, MODEL_LABEL, MODELS, SCRATCH, f1, f2, f3,
                       fauprc, fcount, fpct, fpct3, fsmall, have, load_summaries, metric_row, cal_row, ok, paired_row, plain,
                       run_files, run_jsons, value_ci, warn, wilson)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

_K = {}
MANIFEST = {}


def keys():
    if not _K:
        from make_numbers import build_keys
        _K.update(build_keys())
    return _K


def num(key):
    k = keys()
    if key not in k:
        raise KeyError(f"figure needs missing key {key}")
    return plain(k[key])


def maybe(key, default=""):
    k = keys()
    return plain(k[key]) if key in k else default


def figure(name, message, panels):
    """Register a figure function and its manifest entry."""
    def deco(fn):
        fn.fig_name, fn.message, fn.panels = name, message, panels
        FIGS[name] = fn
        return fn
    return deco


FIGS = {}


def pending_figure(name, text):
    fig, ax = plt.subplots(figsize=(W_FULL, 2.0))
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=9, color=fs.GREY, transform=ax.transAxes)
    save(fig, name)


def model_legend(fig, models, extra=(), ncol=None, y=-0.02, open_for=()):
    h = [Line2D([], [], marker=MK[m], color=COL[m], ls="none", ms=5, label=MODEL_LABEL[m]) for m in models] + list(extra)
    fig.legend(handles=h, loc="lower center", ncol=ncol or len(h), bbox_to_anchor=(0.5, y), handletextpad=0.3, columnspacing=1.2)


def best_model(S, d, pool, col="auprc_mean"):
    ms = [m for m in pool if have(S, d, m)]
    return max(ms, key=lambda m: metric_row(S, d, m)[col]) if ms else None


def dot(ax, x, y, v, lo, hi, m, filled=True, vertical=False, ms=4.8, lw=0.9, color=None):
    """One estimate with its CI; marker and colour follow the model family; open marker = trajectory / alternative arm."""
    c = color or COL[m]
    mk = MK[m]
    kw = dict(fmt=mk, color=c, ms=ms, capsize=1.6, lw=lw, capthick=0.8, mew=1.0)
    if mk in ("x", "+", "1", "*"):
        kw["ms"] = ms + 1.5
    elif not filled:
        kw["mfc"] = "white"
    if vertical:
        ax.errorbar(x, v, yerr=[[max(v - lo, 0)], [max(hi - v, 0)]], **kw)
    else:
        ax.errorbar(v, y, xerr=[[max(v - lo, 0)], [max(hi - v, 0)]], **kw)


# ----------------------------------------------------------------------------- figure 1
SNAP = 2026 + (31 + 28 + 31 + 30 + 31 + 30 + 31 + 31 + 30 + 31 + 17) / 365
X0, X1 = 2013.9, 2030.6


@figure("fig1_design", "Study design: feature years, label windows and splits of the time-correct design and the prior-work-style designs.",
        ["single diagram (no panels): design B rows 2018-2022; release-aligned row; single-year ever-excluded row; prior-work (FAU-style) row"])
def fig1(S):
    fig, ax = plt.subplots(figsize=(W_FULL, 5.6))
    ax.set_xlim(X0, X1)
    ax.set_ylim(-1.6, 12.9)
    ax.grid(False)
    for s_ in ("left", "top", "right"):
        ax.spines[s_].set_visible(False)
    ax.spines["bottom"].set_bounds(2018, 2027)
    ax.set_yticks([])
    ax.set_xticks(range(2018, 2028))
    ax.set_xlabel("Calendar year")
    ax.xaxis.set_label_coords(0.5 * (2018 + 2027 - 2 * X0) / (X1 - X0), -0.07)
    h = 0.62
    ax.axvline(SNAP, color=fs.GREY, ls=(0, (4, 2)), lw=0.8, zorder=0)
    ax.text(SNAP + 0.1, 12.8, "LEIE snapshot\n17 Nov 2026", ha="left", va="top", fontsize=7, color=fs.GREY, bbox=dict(fc="white", ec="none", pad=1))

    def head(y, t):
        ax.text(X0, y, t, fontsize=8.5, fontweight="bold", va="top")

    def left(y, title, sub):
        ax.text(X0, y + 0.1, title, fontsize=7.5, fontweight="bold", va="bottom")
        ax.text(X0, y - 0.1, sub, fontsize=7, va="top", color="#333333")

    def feat(y, yr, c, label=None):
        ax.add_patch(Rectangle((yr, y - h / 2), 1, h, fc=c, ec="white", lw=0.8))
        ax.text(yr + 0.5, y, label or str(yr), color="white", ha="center", va="center", fontsize=7, fontweight="bold")

    def window(y, x0, x1, c, text, tcol="black", fsz=7):
        ax.add_patch(Rectangle((x0, y - h / 2), x1 - x0, h, fc=c, alpha=0.22, ec="none"))
        ax.add_patch(Rectangle((x0, y - h / 2), x1 - x0, h, fc="none", ec=c, hatch="////", lw=0.6))
        ax.text((x0 + x1) / 2, y, text, ha="center", va="center", fontsize=fsz, linespacing=1.1, color=tcol,
                bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.9))

    note = dict(fontsize=7, va="center", bbox=dict(fc="white", ec="none", pad=1.2))
    # --- design B
    head(12.8, "Design B: time-correct")
    rows = [(11.55, 2018, "hist", "2018 features, history"), (10.4, 2019, "train", "2019 features, train"),
            (9.25, 2020, "train", "2020 features, train"), (8.1, 2021, "val", "2021 features, validate"),
            (6.95, 2022, "test", "2022 features, test")]
    for y, yr, role, title in rows:
        c = ROLE[role]
        feat(y, yr, c)
        if role != "hist":
            window(y, yr + 1, yr + 3, c, f"excluded\n{yr + 1}–{yr + 2}")
            sub = f"{maybe(f'partd.data.y{yr}.pos', '?')} positives; {maybe(f'partd.data.y{yr}.dropped', '?')} removed"
        else:
            sub = "for trajectory features"
        left(y, title, sub)
    ax.text(2024.15, 8.1, f"{maybe('partd.data.val.removed', '?')} training-year positives\ndropped from validation\n"
            f"({maybe('partd.data.val.pos.raw', '?')} to {maybe('partd.data.val.pos', '?')} positives)", linespacing=1.15, **note)
    ax.text(2025.2, 6.95, f"{maybe('partd.data.test.pos_overlap_val', '?')} of {maybe('partd.data.test.pos', '?')} also\n"
            f"validation positives;\n{maybe('partd.data.test.pos_overlap_train', '?')} were training positives", linespacing=1.15, **note)
    # --- release-aligned
    head(5.7, "Release-aligned labels (exploratory)")
    y = 4.75
    feat(y, 2022, ROLE["test"])
    ax.plot([2024.5, 2024.5], [y - 0.55, y + 0.55], color=fs.GREY, lw=1.0)
    ax.text(2024.5, y + 0.62, "file released 1 Jul 2024", ha="center", va="bottom", fontsize=7, color="#333333")
    window(y, 2024.5, 2026.5, ROLE["test"], "24 months\nafter release", fsz=6.3)
    pos = maybe("partd.data.Brel.test.pos")
    left(y, "2022 features, test", f"{pos} positives; prior exclusions removed" if pos else "positive if excluded in the 24 months after release")
    # --- design A
    head(3.45, "Design A: single-year, ever excluded")
    y = 2.5
    feat(y, 2022, ROLE["design A"])
    window(y, 2023, SNAP, ROLE["design A"], "ever listed, any date")
    left(y, "2022 features, random 80/20 split", f"{maybe('partd.data.A.test.pos', '?')} test positives; prior exclusions kept")
    # --- prior-work style
    head(1.2, "Prior-work style label (Florida Atlantic University rule), pooled 2019–2022")
    y = 0.25
    for yr in range(2019, 2023):
        feat(y, yr, DCOL["Afau"])
    window(y, 2023, SNAP, DCOL["Afau"], "")
    ax.text(2023.05, y - 0.42, "positive while the data year is\nbefore the end of the exclusion", ha="left", va="top", fontsize=7, color="#333333")
    posf = maybe("partd.data.Afau.test.pos")
    left(y, "2019–2022 pooled",
         f"{posf} test positives; prior exclusions kept" if posf else "prior exclusions kept")
    handles = [Patch(fc="#444444", label="Feature year"), Patch(fc="none", ec="#444444", hatch="////", label="Label window"),
               Patch(fc=ROLE["train"], label="Train"), Patch(fc=ROLE["val"], label="Validation"), Patch(fc=ROLE["test"], label="Test")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=5, handlelength=1.6, columnspacing=1.4)
    save(fig, "fig1_design")


# ----------------------------------------------------------------------------- figure 2
def _box(ax, x, y, w, h, title, lines, fc="#f2f2f2", ec="#444444", lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.12", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h - 0.12, title, ha="center", va="top", fontsize=8, fontweight="bold")
    ax.text(x + 0.2, y + h - 0.62, "\n".join(lines), ha="left", va="top", fontsize=7, linespacing=1.3)


def _arrow(ax, p, q, style="-|>", ls="-", color="#444444", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=0.9, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


@figure("fig2_pipeline", "Workflow from data to labels, designs, features, models and evaluation, with the Part B replication.",
        ["single diagram (no panels): six steps in two rows plus a Part B replication strip"])
def fig2(S):
    fig, ax = plt.subplots(figsize=(W_FULL, 5.4))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 11.0)
    ax.axis("off")
    ax.grid(False)
    w, hh, gap = 4.4, 3.6, 0.5
    top, mid = 7.15, 2.95
    n = lambda k: maybe(k, "?")
    cols = [
        ("1  Data", ["CMS Medicare Part D by", "prescriber, 2019–2022.", f"Rows a year: {n('partd.data.rows.min')}", f"to {n('partd.data.rows.max')}", "",
                    "OIG exclusion list (LEIE):", f"{n('partd.data.leie.rows')} entries,", f"{n('partd.data.leie.npi')} with a prescriber ID"], "#e8eef7"),
        ("2  Labels", ["Positive: first excluded in", "the 24 months after the", "feature year", "",
                      "Types grouped into fraud,", "controlled substance,", "licence and other"], "#e7f3ee"),
        ("3  Designs", ["Prior-work style: random split", "Single-year, ever excluded", "Time-correct (B), plus", "trajectory features",
                       "Release-aligned labels", "Ablation without state and race"], "#fbf1dd"),
        ("4  Features", [f"{n('partd.data.features.n')} base features: claims,", "costs, drug mix, patient mix,", "prescriber type, state,",
                        "rurality, peer z-scores", "", f"+{n('partd.data.features.traj')} year-over-year", "trajectory features"], "#f4e8f0"),
        ("5  Models", ["Logistic regression, LightGBM,", "MLP, ResNet-MLP,", "FT-Transformer, nnPU;", "four simple baselines",
                      "Equal tuning budget:", f"{maybe('tune.ntrials', '6')} configurations per family", "5 seeds"], "#e8f1f8"),
        ("6  Evaluation", ["AUPRC and AUPRC lift, AUROC", "Precision and recall at top k", "Calibration, fairness of flags",
                          "Shared-weight bootstrap:", "95% CIs and paired tests"], "#fbe9e0"),
    ]
    xs = [0.05 + i * (w + gap) for i in range(3)]
    pos = [(xs[0], top), (xs[1], top), (xs[2], top), (xs[0], mid), (xs[1], mid), (xs[2], mid)]
    # with w = 4.3 and gap = 0.65 three boxes span 14.0 units
    for (t, ls_, fc), (x, y) in zip(cols, pos):
        _box(ax, x, y, w, hh, t, ls_, fc=fc)
    for i in (0, 1):
        _arrow(ax, (xs[i] + w + 0.03, top + hh / 2), (xs[i + 1] - 0.03, top + hh / 2))
    for i in (0, 1):
        _arrow(ax, (xs[i] + w + 0.03, mid + hh / 2), (xs[i + 1] - 0.03, mid + hh / 2))
    ymid = (top + mid + hh) / 2
    ax.plot([xs[2] + w / 2, xs[2] + w / 2, xs[0] + w / 2], [top - 0.03, ymid, ymid], color="#444444", lw=0.9)
    _arrow(ax, (xs[0] + w / 2, ymid), (xs[0] + w / 2, mid + hh + 0.03))
    # Part B strip
    bh = 2.3
    ax.add_patch(FancyBboxPatch((0.05, 0.1), 14.2, bh, boxstyle="round,pad=0.0,rounding_size=0.12", fc="white", ec="#444444", lw=0.8, ls=(0, (4, 2))))
    ax.text(0.3, 0.1 + bh - 0.15, "Replication on Medicare Part B (physician services), same pipeline", fontsize=8, fontweight="bold", va="top")
    steps = ["CMS Part B by\nprovider,\n2018–2022", "Same labels and\ndesigns", f"{n('partb.data.features.n')} base features,\nsame layout",
             "Same models and\nselection rules", "Design gap,\ntrajectory gain,\nexclusion types"]
    sw, sg = 2.4, 0.4
    for i, s_ in enumerate(steps):
        x = 0.3 + i * (sw + sg)
        ax.add_patch(FancyBboxPatch((x, 0.3), sw, 1.3, boxstyle="round,pad=0.0,rounding_size=0.1", fc="#f7f7f7", ec="#888888", lw=0.7))
        ax.text(x + sw / 2, 0.95, s_, ha="center", va="center", fontsize=7, linespacing=1.25)
        if i < len(steps) - 1:
            _arrow(ax, (x + sw + 0.02, 0.95), (x + sw + sg - 0.02, 0.95))
    save(fig, "fig2_pipeline")


# ----------------------------------------------------------------------------- figure 3 (label designs)
WRAP_LABEL = {"Afau": "Prior-work label,\nrandom split of rows", "Agrp": "Prior-work label,\nrandom split of prescribers",
              "A": "Single-year,\never excluded", "B": "Time-correct\n(next 24 months)", "Brel": "Release-aligned\n(24 months after release)"}


@figure("fig3_label_designs", "Label design changes the headline numbers: LightGBM AUROC and AUPRC lift under prior-work-style and time-correct designs.",
        ["a: AUROC with 95% CI by label design (LightGBM)", "b: AUPRC lift with 95% CI by label design (LightGBM)"])
def fig3(S):
    designs = [d for d in ["Afau", "Agrp", "A", "B", "Brel"] if have(S, d, "lightgbm")]
    if len(designs) < 2:
        warn("fig3: fewer than two label designs available")
        return
    for d in ("Afau", "Agrp", "A", "B", "Brel"):
        if d not in designs:
            warn(f"fig3: design {d} not available (skipped)")
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 3.0), sharey=True)
    prior = {"Afau", "Agrp", "A"}
    for ax, met, lab, ref in zip(axes, ["auroc", "lift"], ["AUROC", "AUPRC lift (AUPRC / prevalence), log scale"], [0.5, 1.0]):
        for i, d in enumerate(designs):
            v, lo, hi = value_ci(metric_row(S, d, "lightgbm"), met)
            ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", color=DCOL[d], ms=5.5, capsize=2, lw=1.1, mec="black", mew=0.6)
            ax.annotate((f3 if met == "auroc" else f1)(v), (v, i), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)
        np_ = [i for i, d in enumerate(designs) if d in prior]
        if np_:
            ax.axhspan(min(np_) - 0.5, max(np_) + 0.5, color="#eeeeee", zorder=0, lw=0)
        ax.axvline(ref, color=fs.GREY, lw=0.7, ls=(0, (1, 2)))
        ax.set_yticks(range(len(designs)))
        ax.set_ylim(len(designs) - 0.5, -0.5)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticklabels([f"{WRAP_LABEL[d]}\n{fcount(metric_row(S, d, 'lightgbm')['n_pos_test'])} test positives" for d in designs])
    lo0 = min(value_ci(metric_row(S, d, "lightgbm"), "auroc")[1] for d in designs)
    hi0 = max(value_ci(metric_row(S, d, "lightgbm"), "auroc")[2] for d in designs)
    axes[0].set_xlim(min(lo0, 0.5) - 0.03, min(hi0 + 0.03, 1.0))
    axes[1].set_xscale("log")
    hi1 = max(value_ci(metric_row(S, d, "lightgbm"), "lift")[2] for d in designs)
    axes[1].set_xlim(0.8, hi1 * 1.8)
    axes[1].set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
    axes[1].set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200"])
    axes[1].minorticks_off()
    panel(axes[0], "a", -0.62, 1.02)
    panel(axes[1], "b", -0.06, 1.02)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles=[Patch(fc="#eeeeee", ec="#999999", label="Prior-work-style label or split"),
                        Line2D([], [], marker="o", color="k", ls="none", ms=5, label="Point and 95% CI (LightGBM)")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig3_label_designs")


# ----------------------------------------------------------------------------- figure 4
def topk_curves(S, d, m, ks):
    P, R, n, npos = [], [], None, None
    for p in run_files(S, d, m):
        z = np.load(p)
        order = np.argsort(-z["score"], kind="stable")[: ks.max()]
        cs = np.cumsum(z["y"][order])
        P.append(cs[ks - 1] / ks)
        R.append(cs[ks - 1] / z["y"].sum())
        n, npos = len(z["y"]), int(z["y"].sum())
    return np.array(P), np.array(R), n, npos


@figure("fig4_auditor", "What an auditor gets: precision and recall among the top k flagged prescribers, for the best time-correct models and the claim-drop baseline.",
        ["a: precision at top k (k up to 2,000)", "b: recall at top k (k up to 2,000); lines: best design B model, best design B + trajectory model, claim-drop baseline, random ranking"])
def fig4(S):
    ks = np.unique(np.linspace(20, 2000, 100).astype(int))
    bB, bT = best_model(S, "B", MODELS), best_model(S, "Btraj", MODELS)
    series = []
    if bB:
        series.append(("B", bB, f"{MODEL_LABEL[bB]}, time-correct (B)", "-", True))
    if bT:
        series.append(("Btraj", bT, f"{MODEL_LABEL[bT]} + trajectory features", "--", False))
    if have(S, "B", "base_drop"):
        series.append(("B", "base_drop", "Year-over-year claim drop (baseline)", (0, (6, 2)), True))
    else:
        warn("fig4: base_drop baseline not available")
    if not series:
        warn("fig4: no runs")
        return
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 3.4))
    n = npos = None
    for d, m, lab, ls_, filled in series:
        P, R, n_, np_ = topk_curves(S, d, m, ks)
        if not len(P):
            warn(f"fig4: no score files for {d} {m}")
            continue
        n, npos = n_, np_
        for ax, Y in zip(axes, (100 * P, 100 * R)):
            if len(Y) > 1:
                ax.fill_between(ks, Y.min(0), Y.max(0), color=COL[m], alpha=0.12, lw=0)
            ax.plot(ks, Y.mean(0), color=COL[m], ls=ls_, lw=1.2, marker=MK[m], ms=3.6 if m != "base_drop" else 5, markevery=12,
                    mfc=COL[m] if filled else "white", mew=0.9)
    if n is None:
        return
    axes[0].axhline(100 * npos / n, color=fs.GREY, ls=(0, (2, 2)), lw=0.9)
    axes[1].plot(ks, 100 * ks / n, color=fs.GREY, ls=(0, (2, 2)), lw=0.9)
    for ax, lab in zip(axes, ["Precision of the k flagged (%)", "Recall of all positives (%)"]):
        ax.set_xlabel("Number of prescribers flagged (k)")
        ax.set_ylabel(lab)
        ax.set_xlim(0, 2000)
        ax.set_xticks([0, 500, 1000, 1500, 2000])
        ax.set_xticklabels(["0", "500", "1,000", "1,500", "2,000"])
        ax.axvline(500, color=fs.LIGHT, lw=0.8, zorder=0)
        ax.set_ylim(0, None)
    panel(axes[0], "a", -0.16)
    panel(axes[1], "b", -0.16)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    h = [Line2D([], [], color=COL[m], ls=ls_, lw=1.2, marker=MK[m], ms=4, mfc=COL[m] if filled else "white", label=lab)
         for d, m, lab, ls_, filled in series]
    h += [Line2D([], [], color=fs.GREY, ls=(0, (2, 2)), lw=0.9, label="Random ranking"), Patch(fc=fs.LIGHT, label="Range over seeds")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), columnspacing=2.0)
    save(fig, "fig4_auditor")
    return bB


BASE_NAMES = {
    "log_tot_clms": "Total claims (log)", "log_tot_30day_fills": "30-day fills (log)",
    "log_tot_drug_cst": "Total drug cost (log)", "log_tot_day_suply": "Total day supply (log)",
    "log_tot_benes": "Beneficiaries (log)", "log_cost_per_claim": "Cost per claim (log)",
    "log_cost_per_fill": "Cost per fill (log)", "log_cost_per_bene": "Cost per beneficiary (log)",
    "claims_per_bene": "Claims per beneficiary", "fills_per_claim": "Fills per claim", "days_per_claim": "Days per claim",
    "ge65_clm_share": "Claim share, age 65+", "ge65_cost_share": "Cost share, age 65+",
    "brnd_clm_share": "Brand claim share", "brnd_cost_share": "Brand cost share", "gnrc_clm_share": "Generic claim share",
    "gnrc_cost_share": "Generic cost share", "othr_clm_share": "Other-drug claim share", "othr_cost_share": "Other-drug cost share",
    "log_brnd_cost_per_clm": "Brand cost per claim (log)", "log_gnrc_cost_per_clm": "Generic cost per claim (log)",
    "mapd_clm_share": "Medicare Advantage claim share", "pdp_clm_share": "Stand-alone plan claim share",
    "lis_clm_share": "Low-income subsidy claim share", "nonlis_clm_share": "Non-subsidy claim share",
    "lis_cost_share": "Low-income subsidy cost share", "opioid_clm_share": "Opioid claim share",
    "opioid_cost_share": "Opioid cost share", "opioid_days_per_clm": "Opioid days per claim",
    "opioid_clms_per_bene": "Opioid claims per beneficiary", "opioid_rate": "Opioid prescribing rate",
    "opioid_la_rate": "Long-acting opioid rate", "opioid_la_of_opioid": "Long-acting share of opioids",
    "antbtc_clm_share": "Antibiotic claim share", "log_antbtc_cost_per_clm": "Antibiotic cost per claim (log)",
    "antpsy_share_ge65": "Antipsychotic share, age 65+", "bene_avg_age": "Mean beneficiary age",
    "bene_avg_risk": "Mean beneficiary risk score", "age_lt65_share": "Beneficiaries under 65",
    "age_65_74_share": "Beneficiaries 65–74", "age_75_84_share": "Beneficiaries 75–84",
    "age_gt84_share": "Beneficiaries over 84", "race_wht_share": "White beneficiary share",
    "race_black_share": "Black beneficiary share", "race_api_share": "Asian/Pacific beneficiary share",
    "race_hspnc_share": "Hispanic beneficiary share", "race_natind_share": "Native American beneficiary share",
    "race_othr_share": "Other-race beneficiary share", "female_share": "Female beneficiary share",
    "dual_share": "Dual-eligible share", "is_org": "Organisation flag",
    "state_code": "State", "type_code": "Prescriber type", "ruca_code": "Rurality (RUCA) code", "traj_new": "New prescriber flag"}
TRAJ_BASE = {"clms": "claims", "fills": "30-day fills", "cost": "drug cost", "days": "day supply", "benes": "beneficiaries",
             "brnd_cost_share": "brand cost share", "opioid_clms": "opioid claims", "opioid_rate": "opioid rate",
             "opioid_la_clms": "long-acting opioid claims", "opioid_la_rate": "long-acting opioid rate",
             "antpsy_clms": "antipsychotic claims (65+)"}


def readable(n):
    if n in BASE_NAMES:
        return BASE_NAMES[n]
    if n.startswith("z_") and n[2:] in BASE_NAMES:
        return "Peer z: " + BASE_NAMES[n[2:]][0].lower() + BASE_NAMES[n[2:]][1:]
    if n.startswith("na_"):
        return "Missing: " + n[3:].replace("_", " ")
    if n[:2] in ("d_", "r_") and n[2:] in TRAJ_BASE:
        return (f"Change in {TRAJ_BASE[n[2:]]}" if n[0] == "d" else f"Ratio to prior year: {TRAJ_BASE[n[2:]]}")
    return n.replace("_", " ")



# ----------------------------------------------------------------------------- figure 5
@figure("fig5_trajectory", "Year-over-year change features add discrimination, but a plain claim-drop baseline already recovers part of it.",
        ["a: AUROC gain of trajectory features (Btraj minus B) with 95% CI, LightGBM and ResNet-MLP", "b: AUPRC lift gain, same",
         "c: AUROC of the claim-drop baseline and of the models without and with trajectory features",
         "d: AUPRC lift of the same methods", "e: top-15 gain importance of the trajectory LightGBM (refit under the v3 configuration)"])
def fig5(S):
    imp_p = FIGDIR / "data" / "btraj_importance_v3.json"
    imp = json.loads(imp_p.read_text(encoding="utf-8")) if imp_p.exists() else None
    if imp is None:
        warn("fig5: figures/data/btraj_importance_v3.json missing (run btraj_refit.py); importance panel skipped")
    fig = plt.figure(figsize=(W_FULL, 4.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.15, 1.5], hspace=0.62, wspace=1.7, left=0.11, right=0.985, top=0.93, bottom=0.12)
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    c, d_ = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    e = fig.add_subplot(gs[:, 2]) if imp else None
    lab = {"lightgbm": "LightGBM", "resnet": "ResNet-MLP"}
    for ax, met, xl in zip((a, b), ("auroc", "lift"), ("AUROC gain (trajectory minus B)", "AUPRC lift gain")):
        for yi, m in enumerate(("lightgbm", "resnet")):
            r = paired_row(S, ("Btraj", m), ("B", m), met)
            if r is None:
                continue
            ax.errorbar(r["diff"], yi, xerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]], fmt=MK[m], color=COL[m], ms=5, capsize=2, lw=1)
        ax.axvline(0, color=fs.GREY, lw=0.7)
        ax.set_yticks([0, 1])
        ax.set_yticklabels([lab["lightgbm"], lab["resnet"]])
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
    ents = [("base_drop", "B", "Claim-drop baseline", True), ("lightgbm", "B", "LightGBM", True), ("lightgbm", "Btraj", "LightGBM + trajectory", False),
            ("resnet", "B", "ResNet-MLP", True), ("resnet", "Btraj", "ResNet-MLP + trajectory", False)]
    ents = [t for t in ents if have(S, t[1], t[0])]
    for ax, met, xl, ref in zip((c, d_), ("auroc", "lift"), ("AUROC", "AUPRC lift"), (0.5, 1.0)):
        for yi, (m, dz, name, filled) in enumerate(ents):
            v, lo, hi = value_ci(metric_row(S, dz, m), met)
            dot(ax, 0, yi, v, lo, hi, m, filled=filled)
        ax.axvline(ref, color=fs.GREY, lw=0.7, ls=(0, (1, 2)))
        ax.set_yticks(range(len(ents)))
        ax.set_yticklabels([t[2] for t in ents] if ax is c else [t[2] for t in ents])
        ax.set_ylim(len(ents) - 0.5, -0.5)
        ax.margins(x=0.2)
        ax.set_ylim(len(ents) - 0.5, -0.5)
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
    if e is not None:
        g = np.array(imp["gain"])
        share = 100 * g / g.sum()
        top = np.argsort(-share)[:15][::-1]
        traj = set(json.loads((rio.DATASETS["partd"]["proc"] / "traj_spec.json").read_text(encoding="utf-8")))
        cols = [OI["vermillion"] if imp["features"][i] in traj else OI["blue"] for i in top]
        e.barh(range(15), share[top], color=cols, height=0.7)
        for bar, i in zip(e.patches, top):
            if imp["features"][i] in traj:
                bar.set_hatch("////")
                bar.set_edgecolor("white")
        e.set_yticks(range(15))
        e.set_yticklabels([readable(imp["features"][i]) for i in top], fontsize=7)
        e.set_xlim(0, share.max() * 2.3)
        e.set_xlabel("Share of total gain (%)")
        e.grid(axis="y", visible=False)
        e.legend(handles=[Patch(fc=OI["vermillion"], hatch="////", ec="white", label="Trajectory feature"), Patch(fc=OI["blue"], label="Base feature")],
                 loc="lower right", fontsize=6.5, handlelength=1.0, borderaxespad=0.2)
    for ax, l, dx in zip((a, b, c, d_), "abcd", (-0.5, -0.5, -0.78, -0.78)):
        panel(ax, l, dx, 1.06)
    if e is not None:
        panel(e, "e", -0.9, 1.0)
    save(fig, "fig5_trajectory")


# ----------------------------------------------------------------------------- figure 6
def _tte(ds="partd"):
    t = rio.extra_csv(ds, "time_to_exclusion.csv")
    return t


@figure("fig6_families", "Performance differs by exclusion-type family, and how much of the label is called fraud depends on the grouping.",
        ["a: AUROC by exclusion-type family (paper grouping), design B models and claim-drop baseline; error bars are SD over seeds",
         "b: share of positives counted as fraud under the three groupings, designs B and A"])
def fig6(S):
    t = _tte()
    g = rio.extra_csv("partd", "family_groupings_results.csv")
    if t is None and g is None:
        warn("fig6: no extra tables")
        return
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 3.5), gridspec_kw={"width_ratios": [1.7, 1.0]})
    ax = axes[0]
    series = [("B", m) for m in MODELS + ["base_drop"]] + [("Btraj", "lightgbm")]
    if t is not None:
        sub = t[t.subgroup.str.startswith("family_")]
        series = [(d, m) for d, m in series if ((sub.design == d) & (sub.model == m)).any()]
        step = 0.1
        for i, (d, m) in enumerate(series):
            x0 = (i - (len(series) - 1) / 2) * step
            for fi, f in enumerate(FAMILIES):
                r = sub[(sub.design == d) & (sub.model == m) & (sub.subgroup == f"family_{f}")]
                if r.empty or not ok(r.iloc[0]["auroc_mean"]):
                    continue
                r = r.iloc[0]
                dot(ax, fi + x0, 0, r["auroc_mean"], r["auroc_mean"] - r["auroc_sd"], r["auroc_mean"] + r["auroc_sd"], m,
                    filled=(d == "B"), vertical=True, ms=4.4)
        n = sub[sub.design == "B"].drop_duplicates("subgroup").set_index("subgroup")["n_pos"]
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"{textwrap.fill(FAMILY_LABEL[f], 13)}\n{int(n.get(f'family_{f}', 0))} positives" for f in FAMILIES])
        ax.axhline(0.5, color=fs.GREY, lw=0.7, ls=(0, (1, 2)))
        ax.set_ylabel("AUROC, family positives vs all negatives")
        ax.set_ylim(0.3, 1.0)
        ax.grid(axis="x", visible=False)
    ax = axes[1]
    if g is not None:
        order = [("paper", "fraud", "Paper\ngrouping"), ("mandatory_vs_permissive", "mandatory_1128a", "Mandatory\nsections"),
                 ("alt_fraud", "alt_fraud", "FAU-style\nfraud set")]
        w = 0.36
        for j, (d, c, hatch, lab) in enumerate([("B", DCOL["B"], "", "Design B (time-correct)"), ("A", DCOL["A"], "////", "Design A (single-year)")]):
            for i, (gname, fam, _) in enumerate(order):
                r = g[(g.design == d) & (g.grouping == gname) & (g.family == fam)]
                if r.empty:
                    continue
                share = 100 * r.iloc[0]["share_of_positives"]
                ax.bar(i + (j - 0.5) * w, share, w, color=c, hatch=hatch, ec="white" if hatch else c, lw=0.5, label=lab if i == 0 else None)
                ax.text(i + (j - 0.5) * w, share + 1.5, f"{share:.0f}%", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(3))
        ax.set_xticklabels([o[2] for o in order])
        ax.set_ylabel("Positives counted as fraud (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", fontsize=7)
    panel(axes[0], "a", -0.1, 1.03)
    panel(axes[1], "b", -0.2, 1.03)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    if t is not None:
        h = [Line2D([], [], marker=MK[m], color=COL[m], ls="none", ms=5, mfc=COL[m] if d == "B" else "white", mew=1.0,
                    label=MODEL_LABEL[m] if d == "B" else "LightGBM + trajectory") for d, m in series]
        fig.legend(handles=h, loc="lower center", ncol=min(len(h), 5), bbox_to_anchor=(0.4, 0.0), columnspacing=1.0, handletextpad=0.2)
    save(fig, "fig6_families")


# ----------------------------------------------------------------------------- figure 7
EDGES = [0, 100, 500, 1000, 2000, 5000, 10000, 50000, 200000]
BIN_TXT = ["1–100", "101–500", "501–1,000", "1,001–2,000", "2,001–5,000", "5,001–10,000", "10,001–50,000",
           "50,001–200,000", "rest"]


def rank_bins(S, d, m):
    per = []
    for p in run_files(S, d, m):
        z = np.load(p)
        s = z["score"].astype(np.float64)
        order = np.argsort(-s, kind="stable")
        s, y = s[order], z["y"][order]
        edges = EDGES + [len(s)]
        per.append([(s[a:b].mean(), y[a:b].sum(), b - a) for a, b in zip(edges[:-1], edges[1:])])
    if not per:
        return None
    arr = np.array(per)  # seeds x bins x 3
    return arr[:, :, 0].mean(0), arr[:, :, 1].mean(0), arr[0, :, 2]


@figure("fig7_calibration", "Predicted risk is higher than the observed rate in the top-scored bins; recalibration slopes are below 1.",
        ["a: observed vs predicted event rate in score-rank bins, LightGBM design B and design B + trajectory (log axes, 95% Wilson intervals)",
         "b: same for logistic regression, MLP, ResNet-MLP and FT-Transformer in design B; legend gives the recalibration slope"])
def fig7(S):
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 3.9), sharey=True)
    ymin = 2e-5
    sets = [[("B", "lightgbm", "o", "-", True), ("Btraj", "lightgbm", "o", "--", False)],
            [("B", m, MK[m], LS[m], True) for m in ("logreg", "mlp", "resnet", "ft")]]
    allx = []
    for ax, items in zip(axes, sets):
        for d, m, mk, ls_, filled in items:
            c = cal_row(S, d, m)
            bins = rank_bins(S, d, m)
            if c is None or bins is None:
                warn(f"fig7: no calibration or scores for {d} {m}")
                continue
            pred, k, n = bins
            obs = k / n
            lo, hi = zip(*[wilson(round(ki), int(ni)) for ki, ni in zip(k, n)])
            lo, hi = np.array(lo), np.array(hi)
            pred = np.clip(pred, 1e-9, 1)
            allx += list(pred)
            nz = obs > 0
            slope = c["cal_slope_mean"]
            lab = (f"{MODEL_LABEL[m]}" + (" + trajectory" if d == "Btraj" else "") + f" (slope {f2(slope)})")
            ax.errorbar(pred[nz], obs[nz], yerr=[obs[nz] - lo[nz], hi[nz] - obs[nz]], fmt=mk + ls_ if isinstance(ls_, str) else mk, color=COL[m],
                        ms=4, lw=0.9, capsize=1.5, mfc=COL[m] if filled else "white", label=lab, ls=ls_ if not isinstance(ls_, str) else None)
            ax.plot(pred[~nz], np.full((~nz).sum(), ymin * 1.2), "v", color=COL[m], mfc="white", ms=4, mew=0.9)
    lim = [ymin, 1]
    for ax in axes:
        ax.plot(lim, lim, color=fs.GREY, lw=0.7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Mean predicted risk in bin")
        ax.legend(loc="upper left", fontsize=7)
        ax.set_ylim(ymin, 0.5)
    axes[0].set_xlim(1e-5, 1.0)
    axes[1].set_xlim(1e-8, 1.0)
    axes[0].set_ylabel("Observed event rate in bin")
    panel(axes[0], "a", -0.16, 1.02)
    panel(axes[1], "b", -0.05, 1.02)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.text(0.5, 0.0, "Bins by score rank: top 100, 101–500, 501–1,000, 1,001–2,000, 2,001–5,000, 5,001–10,000, "
             "10,001–50,000, 50,001–200,000, rest.\nTriangles at the bottom: no events in the bin. Grey line: perfect calibration.",
             ha="center", va="bottom", fontsize=7, color="#333333")
    save(fig, "fig7_calibration")


# ----------------------------------------------------------------------------- figure 8
def short(s, n=30):
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


@figure("fig8_fairness", "Top-500 flags are not spread in proportion to group size: flag-to-base ratio and precision for the groups with most flags.",
        ["a: flag share / base share by prescriber type (top 8 by flags), design B and B + trajectory, LightGBM", "b: precision of the flags by prescriber type",
         "c: flag share / base share by state (top 10 by flags)", "d: precision of the flags by state; cells with fewer than 11 flags are marked <11"])
def fig8(S, k=500):
    g = rio.extra_csv("partd", "fairness_groupwise.csv")
    if g is None:
        warn("fig8: no fairness_groupwise.csv")
        return
    g = g[(g.seed.astype(str) == "mean") & (g.k == k) & (g.model == "lightgbm")]
    base = g[g.design == "B"]
    if base.empty:
        warn("fig8: no design B LightGBM rows")
        return
    arms = [("B", "o", OI["black"], "Design B", True), ("Btraj", "D", OI["vermillion"], "Design B + trajectory", False)]
    fig = plt.figure(figsize=(W_FULL, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.6], height_ratios=[8, 10], hspace=0.38, wspace=0.08, left=0.3, right=0.98, top=0.95, bottom=0.14)
    panels = [("Prescriber type", "type", 8, gs[0, 0], gs[0, 1]), ("State", "state", 10, gs[1, 0], gs[1, 1])]
    ov = rio.extra_csv("partd", "fairness_high_ratio.csv")
    letters = iter("abcd")
    for title, gv, top, gl, gr in panels:
        s = base[(base.group_var == gv) & (base.n_flag >= 11)].sort_values("n_flag", ascending=False).head(top)
        groups = list(s.group)
        axl, axr = fig.add_subplot(gl), fig.add_subplot(gr, sharey=None)
        for gi, grp in enumerate(groups):
            for ai, (d, mk, c, lab, filled) in enumerate(arms):
                r = g[(g.design == d) & (g.group_var == gv) & (g.group == grp)]
                y = gi + (ai - 0.5) * 0.36
                if r.empty:
                    continue
                r = r.iloc[0]
                if not ok(r.n_flag) or r.n_flag < 11:
                    axl.text(0.02, y, "<11", fontsize=6.5, va="center", color=c, transform=axl.get_yaxis_transform())
                    axr.text(0.02, y, "<11", fontsize=6.5, va="center", color=c, transform=axr.get_yaxis_transform())
                    continue
                lo, hi = wilson(r.n_flag, k)
                axl.errorbar(r.ratio, y, xerr=[[r.ratio - lo / r.base_share], [hi / r.base_share - r.ratio]], fmt=mk, color=c, ms=4,
                             mfc=c if filled else "white", lw=0.8, capsize=1.2)
                if ok(r.n_tp):
                    pr = r.n_tp / r.n_flag
                    plo, phi = wilson(round(r.n_tp), round(r.n_flag))
                    axr.errorbar(100 * pr, y, xerr=[[100 * (pr - plo)], [100 * (phi - pr)]], fmt=mk, color=c, ms=4, mfc=c if filled else "white",
                                 lw=0.8, capsize=1.2)
                else:
                    axr.text(0.03, y, "<11 hits", fontsize=6.5, va="center", color=c, transform=axr.get_yaxis_transform())
        axl.axvline(1, color=fs.GREY, lw=0.8)
        axl.set_xscale("log")
        axl.set_xlim(0.25, 60)
        axl.set_xticks([0.3, 1, 3, 10, 30])
        axl.set_xticklabels(["0.3", "1", "3", "10", "30"])
        axl.set_yticks(range(len(groups)))
        axl.set_yticklabels([textwrap.fill(x, 24) for x in groups])
        axl.set_ylim(len(groups) - 0.5, -0.5)
        axr.set_ylim(len(groups) - 0.5, -0.5)
        axr.set_yticks(range(len(groups)))
        axr.set_yticklabels([])
        axr.set_xlim(0, 40)
        axl.set_title(f"{title}: flag share / base share", fontsize=7.5, loc="left")
        axr.set_title("Precision of flags (%)", fontsize=7.5, loc="left")
        axl.grid(axis="y", visible=False)
        axr.grid(axis="y", visible=False)
        panel(axl, next(letters), -0.62, 1.02)
        panel(axr, next(letters), -0.12, 1.02)
        if ov is not None:
            o = ov[(ov.design == "B") & (ov.model == "lightgbm") & (ov.k == k)]
            if len(o):
                axr.axvline(100 * o.iloc[0]["overall_precision"], color=fs.GREY, lw=0.8, ls=(0, (2, 2)))
    axl_last = fig.axes[-2]
    axl_last.set_xlabel(f"Flag share in the top {k} divided by base share (log scale)")
    fig.axes[-1].set_xlabel("Precision (%), 95% Wilson interval")
    h = [Line2D([], [], marker=mk, color=c, ls="none", ms=5, mfc=c if filled else "white", label=lab) for d, mk, c, lab, filled in arms]
    h.append(Line2D([], [], color=fs.GREY, lw=0.8, label="Ratio 1: flags match base share"))
    h.append(Line2D([], [], color=fs.GREY, lw=0.8, ls=(0, (2, 2)), label="Overall precision, design B"))
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.6, 0.0), columnspacing=1.5)
    save(fig, "fig8_fairness")


# ----------------------------------------------------------------------------- graphical abstract
@figure("graphical_abstract", "Graphical abstract: prior-work-style design vs time-correct design, best time-correct model, top-500 precision.",
        ["a: AUPRC lift of LightGBM (log scale, 95% CI) under the prior-work-style label and split vs the time-correct design, with the lift ratio and the AUROC of both",
         "b: best time-correct model (exploratory) with AUROC and AUPRC lift", "c: what the top 500 flags hold: hits among 500 (squares), precision with 95% CI and reviews per hit"])
def graphical_abstract(S):
    k = keys()
    fig = plt.figure(figsize=(W_FULL, 3.7))
    fig.text(0.01, 0.975, "Predicting later Medicare exclusion from Part D prescribing", fontsize=9.5, fontweight="bold", va="top")
    heads = ["Label design matters", "Best time-correct model", "Top 500 flags"]
    xs, w, y0, hh = [0.01, 0.345, 0.68], 0.31, 0.06, 0.80
    for x, t, l in zip(xs, heads, "abc"):
        fig.patches.append(FancyBboxPatch((x, y0), w, hh, boxstyle="round,pad=0,rounding_size=0.015", transform=fig.transFigure,
                                          fc="#f6f6f6", ec="#444444", lw=0.8, zorder=-5))
        fig.text(x + 0.012, y0 + hh - 0.02, f"{l}  {t}", fontsize=8.5, fontweight="bold", va="top")
    # panel a
    axa = fig.add_axes([xs[0] + 0.085, y0 + 0.30, w - 0.115, 0.34])
    ds_ = [(d, lab) for d, lab in (("Afau", "Prior-work\nstyle"), ("B", "Time-correct")) if have(S, d, "lightgbm")]
    lifts = {}
    for i, (d, lab) in enumerate(ds_):
        v, lo, hi = value_ci(metric_row(S, d, "lightgbm"), "lift")
        lifts[d] = v
        axa.bar(i, v, 0.55, color=DCOL[d], ec="black", lw=0.5)
        axa.errorbar(i, v, yerr=[[v - lo], [hi - v]], color="black", capsize=3, lw=1)
        axa.text(i, hi * 1.12, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axa.set_yscale("log")
    axa.set_ylim(1, max(lifts.values()) * 8 if lifts else None)
    axa.set_xticks(range(len(ds_)))
    axa.set_xticklabels([l for _, l in ds_])
    axa.set_ylabel("AUPRC lift, LightGBM (log)")
    axa.set_facecolor("none")
    axa.grid(axis="x", visible=False)
    if "Afau" in lifts and "B" in lifts:
        ratio = lifts["Afau"] / lifts["B"]
        fig.text(xs[0] + 0.012, y0 + 0.095, f"Prior-work style: AUPRC lift about\n{ratio:.0f} times the time-correct value\n"
                 f"(AUROC {num('partd.Afau.lightgbm.auroc')} vs {num('partd.B.lightgbm.auroc')})", fontsize=7, va="center", linespacing=1.3)
    # panel b
    bm = k.get("partd.besttc.key")
    if bm:
        t = (f"{num('partd.besttc.model')}\n{num('partd.besttc.designlabel')}\n(exploratory)\n\nAUROC\n{num('partd.besttc.auroc')}\n({num('partd.besttc.auroc.ci')})\n\n"
             f"AUPRC lift\n{num('partd.besttc.lift')}\n({num('partd.besttc.lift.ci')})")
        fig.text(xs[1] + w / 2, y0 + hh - 0.1, t, fontsize=8, ha="center", va="top", linespacing=1.35)
    # panel c
    axc = fig.add_axes([xs[2] + 0.04, y0 + 0.30, w - 0.08, 0.38])
    r = metric_row(S, k.get("partd.besttc.design", "B"), bm) if bm else None
    if r is not None:
        hits = int(round(500 * r["p@500_mean"]))
        nx, ny = 25, 20
        for i in range(500):
            cx, cy = i % nx, i // nx
            axc.add_patch(Rectangle((cx, ny - 1 - cy), 0.8, 0.8, fc=OI["vermillion"] if i < hits else "#d0d0d0", ec="none"))
        axc.set_xlim(-0.2, nx)
        axc.set_ylim(-0.2, ny)
        axc.axis("off")
        fig.text(xs[2] + w / 2, y0 + 0.25, f"{hits} of 500 flagged were later excluded\nPrecision {num('partd.besttc.p500.pct.full')}\n"
                 f"about 1 hit in every {int(np.floor(1 / r['p@500_mean'] + 0.5))} reviews", fontsize=7, ha="center", va="top", linespacing=1.3)
    fig.text(0.5, 0.012, "Scores rank prescribers for review; they do not show fraud.", fontsize=7.5, ha="center", va="bottom", color=fs.GREY)
    save(fig, "graphical_abstract")


# ----------------------------------------------------------------------------- supplement figures
def _grid_rows(ax, labels):
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)


@figure("figS1_deep_v2_vs_v3", "Deep models before and after the equal-budget tuning and validation changes (design B).",
        ["a: AUROC, earlier configuration (open) and final configuration (filled), 95% CI", "b: AUPRC lift, same"])
def figS1(S):
    ms = [m for m in DEEP if have(S, "B", m) and have(S, "B", m, v2=True)]
    if not ms:
        warn("figS1: no earlier-configuration results (v2) to compare; skipped")
        return pending_figure("figS1_deep_v2_vs_v3", "Earlier-configuration results not available")
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 2.9), sharey=True)
    for ax, met, lab, ref in zip(axes, ("auroc", "lift"), ("AUROC", "AUPRC lift"), (0.5, 1.0)):
        for i, m in enumerate(ms):
            for off, v2, filled in ((-0.14, True, False), (0.14, False, True)):
                v, lo, hi = value_ci(metric_row(S, "B", m, v2=v2), met)
                dot(ax, 0, i + off, v, lo, hi, m, filled=filled)
        ax.axvline(ref, color=fs.GREY, lw=0.7, ls=(0, (1, 2)))
        ax.set_xlabel(lab)
    _grid_rows(axes[0], [MODEL_LABEL[m] for m in ms])
    panel(axes[0], "a", -0.42, 1.03)
    panel(axes[1], "b", -0.06, 1.03)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles=[Line2D([], [], marker="o", color="#444444", mfc="white", ls="none", ms=5, label="Earlier configuration"),
                        Line2D([], [], marker="o", color="#444444", ls="none", ms=5, label="Final configuration")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    save(fig, "figS1_deep_v2_vs_v3")


@figure("figS2_partb_replication", "Replication on Medicare Part B: label-design gap and trajectory gain for LightGBM.",
        ["a: AUROC by label design, Part D and Part B (95% CI)", "b: AUPRC lift by label design, Part D and Part B (95% CI)"])
def figS2(S):
    try:
        SB = load_summaries("partb")
    except Exception as e:  # noqa: BLE001
        warn(f"figS2: Part B summaries not readable ({e!r})")
        SB = None
    designs = [d for d in ("Afau", "A", "B", "Btraj", "Brel") if SB is not None and SB.get("metrics") is not None and have(SB, d, "lightgbm")]
    if not designs:
        warn("figS2: no Part B results yet; placeholder written")
        return pending_figure("figS2_partb_replication", "Part B replication not available yet")
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 3.0), sharey=True)
    for ax, met, lab, ref in zip(axes, ("auroc", "lift"), ("AUROC", "AUPRC lift"), (0.5, 1.0)):
        for i, d in enumerate(designs):
            for off, (SS, mk, filled, c) in zip((-0.15, 0.15), ((S, "o", True, OI["blue"]), (SB, "s", False, OI["vermillion"]))):
                if SS is None or not have(SS, d, "lightgbm"):
                    continue
                v, lo, hi = value_ci(metric_row(SS, d, "lightgbm"), met)
                ax.errorbar(v, i + off, xerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt=mk, color=c, ms=5, capsize=1.8, lw=1,
                            mfc=c if filled else "white", mew=1.0)
        ax.axvline(ref, color=fs.GREY, lw=0.7, ls=(0, (1, 2)))
        ax.set_xlabel(lab)
    _grid_rows(axes[0], [DESIGN_LABEL.get(d, d) for d in designs])
    panel(axes[0], "a", -0.55, 1.03)
    panel(axes[1], "b", -0.06, 1.03)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles=[Line2D([], [], marker="o", color=OI["blue"], ls="none", ms=5, label="Part D (prescribers)"),
                        Line2D([], [], marker="s", color=OI["vermillion"], mfc="white", ls="none", ms=5, label="Part B (providers)")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    save(fig, "figS2_partb_replication")


@figure("figS3_sensitivity", "Sensitivity checks: removing state and race features, and removing validation-year positives from the test set.",
        ["a: AUROC of LightGBM with and without state and race features (design B and B + trajectory, 95% CI)",
         "b: AUPRC lift on the full test set and on the test set without validation-year positives (seed means)"])
def figS3(S):
    pairs = [("B", "Bnosens", "Design B"), ("Btraj", "Btrajnosens", "Design B + trajectory")]
    pairs = [p for p in pairs if have(S, p[0], "lightgbm") and have(S, p[1], "lightgbm")]
    sens = [(m, run_jsons(S, "B", m)) for m in MODELS + ["base_drop"]]
    sens = [(m, js) for m, js in sens if js and "sensitivity_excl_val_positives" in js[0]]
    if not pairs and not sens:
        warn("figS3: neither ablation designs nor sensitivity results available")
        return pending_figure("figS3_sensitivity", "Sensitivity results not available yet")
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 3.0))
    ax = axes[0]
    for i, (d0, d1, lab) in enumerate(pairs):
        for off, d, filled, name in ((-0.15, d0, True, "With state and race"), (0.15, d1, False, "Without state and race")):
            v, lo, hi = value_ci(metric_row(S, d, "lightgbm"), "auroc")
            dot(ax, 0, i + off, v, lo, hi, "lightgbm", filled=filled)
    if pairs:
        _grid_rows(ax, [p[2] for p in pairs])
        ax.set_xlabel("AUROC, LightGBM")
        ax.legend(handles=[Line2D([], [], marker="o", color=COL["lightgbm"], ls="none", ms=5, label="With state and race"),
                           Line2D([], [], marker="o", color=COL["lightgbm"], mfc="white", ls="none", ms=5, label="Without state and race")],
                  loc="lower right", fontsize=7)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "Ablation designs not available yet", ha="center", va="center", transform=ax.transAxes, color=fs.GREY)
    ax = axes[1]
    for i, (m, js) in enumerate(sens):
        full = [j["metrics"]["auprc"]["value"] / j["prevalence"] if "prevalence" in j else np.nan for j in js]
        s0 = js[0]["sensitivity_excl_val_positives"]
        part = np.mean([j["sensitivity_excl_val_positives"]["metrics"]["auprc"]["value"] / j["sensitivity_excl_val_positives"]["prevalence"] for j in js])
        row = metric_row(S, "B", m)
        fv = value_ci(row, "lift")[0]
        ax.plot([fv, part], [i, i], color=COL[m], lw=1.0, zorder=1)
        ax.plot(fv, i, MK[m], color=COL[m], ms=5, zorder=2)
        ax.plot(part, i, MK[m], color=COL[m], mfc="white", ms=5, mew=1.0, zorder=2)
    if sens:
        _grid_rows(ax, [MODEL_LABEL[m] for m, _ in sens])
        ax.set_xlabel("AUPRC lift, design B")
        ax.legend(handles=[Line2D([], [], marker="o", color="#444444", ls="none", ms=5, label="All test positives"),
                           Line2D([], [], marker="o", color="#444444", mfc="white", ls="none", ms=5, label="Validation-year positives removed")],
                  loc="upper right", fontsize=7)
    panel(axes[0], "a", -0.38, 1.03)
    panel(axes[1], "b", -0.55, 1.03)
    fig.tight_layout()
    save(fig, "figS3_sensitivity")


@figure("figS4_tuning", "Equal-budget tuning: validation AUROC of each random-search configuration, by family.",
        ["one panel per model family: validation AUROC for each trial; filled marker = selected configuration"])
def figS4(S):
    tdir = Path(rio.CFG["tuning"])
    files = sorted(tdir.glob("*__t*.json")) if tdir.exists() else []
    if not files:
        warn(f"figS4: no tuning trials in {tdir}")
        return pending_figure("figS4_tuning", "Tuning trials not available yet")
    trials = {}
    for p in files:
        j = json.loads(p.read_text(encoding="utf-8"))
        trials.setdefault(j["family"], []).append(j)
    fams = [f for f in MODELS if f in trials] + [f for f in trials if f not in MODELS]
    n = len(fams)
    nc = min(n, 3)
    nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(W_FULL, 1.9 * nr + 0.4), squeeze=False)
    cfgp = rio.CODE / "config_v3.json"
    chosen = json.loads(cfgp.read_text(encoding="utf-8")).get("tuning", {}).get("chosen", {}) if cfgp.exists() else {}
    for ax, f in zip(axes.ravel(), fams):
        ts = sorted(trials[f], key=lambda j: int(j["trial"].split("__t")[1]))
        x = [int(j["trial"].split("__t")[1]) for j in ts]
        y = [j["val_auroc"] for j in ts]
        best = next((j for j in ts if f in chosen and j["trial"] == chosen[f]["trial"]), max(ts, key=lambda j: j["val_auroc"]))
        c = COL.get(f, OI["black"])
        ax.plot(x, y, marker=MK.get(f, "o"), color=c, ls="none", ms=4.5, mfc="white", mew=1.0)
        ax.plot(int(best["trial"].split("__t")[1]), best["val_auroc"], marker=MK.get(f, "o"), color=c, ms=6)
        ax.set_title(MODEL_LABEL.get(f, f), fontsize=8, loc="left")
        ax.set_xticks(x)
        ax.grid(axis="x", visible=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Trial")
    for ax in axes[:, 0]:
        ax.set_ylabel("Validation AUROC")
    for ax, l in zip(axes.ravel()[:n], "abcdefghi"):
        panel(ax, l, -0.2, 1.1)
    fig.tight_layout()
    save(fig, "figS4_tuning")


@figure("figS5_time_to_exclusion", "Time to exclusion: share of later positives found in the top 1,000 flags, by year of exclusion.",
        ["a: design B", "b: design B + trajectory features (models available); bars show seed means, ticks the SD over seeds"])
def figS5(S):
    t = _tte()
    if t is None:
        warn("figS5: no time_to_exclusion.csv")
        return pending_figure("figS5_time_to_exclusion", "Time-to-exclusion table not available")
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 3.2), sharey=True)
    grp = [("excl_2023", "Excluded in 2023"), ("excl_2024", "Excluded in 2024")]
    any_ = False
    for ax, d, lab in zip(axes, ("B", "Btraj"), ("Design B (time-correct)", "Design B + trajectory")):
        ms = [m for m in MODELS + ["base_drop"] if ((t.design == d) & (t.model == m)).any()]
        if not ms:
            ax.axis("off")
            ax.text(0.5, 0.5, "No results for this design", ha="center", va="center", transform=ax.transAxes, color=fs.GREY)
            continue
        any_ = True
        w = 0.8 / len(ms)
        for gi, (gname, glab) in enumerate(grp):
            for mi, m in enumerate(ms):
                r = t[(t.design == d) & (t.model == m) & (t.subgroup == gname)]
                if r.empty:
                    continue
                r = r.iloc[0]
                x = gi + (mi - (len(ms) - 1) / 2) * w
                ax.bar(x, 100 * r["rfull@1000_mean"], w * 0.9, color=COL[m], ec="white", lw=0.4,
                       hatch="//" if m in BASELINES else None)
                if r["rfull@1000_sd"] > 0:
                    ax.errorbar(x, 100 * r["rfull@1000_mean"], yerr=100 * r["rfull@1000_sd"], color="black", lw=0.7, capsize=1.2)
        n = t[(t.design == d) & (t.model == ms[0])].set_index("subgroup")["n_pos"]
        ax.set_xticks(range(2))
        ax.set_xticklabels([f"{glab}\n{int(n.get(g, 0))} positives" for g, glab in grp])
        ax.set_title(lab, fontsize=8, loc="left")
        ax.grid(axis="x", visible=False)
    if not any_:
        return pending_figure("figS5_time_to_exclusion", "Time-to-exclusion table has no usable rows")
    axes[0].set_ylabel("Positives found in top 1,000 (%)")
    panel(axes[0], "a", -0.14, 1.07)
    panel(axes[1], "b", -0.05, 1.07)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    ms_all = [m for m in MODELS + ["base_drop"] if (t.model == m).any()]
    h = [Patch(fc=COL[m], hatch="//" if m in BASELINES else None, ec="white", label=MODEL_LABEL[m]) for m in ms_all]
    fig.legend(handles=h, loc="lower center", ncol=min(5, len(h)), bbox_to_anchor=(0.5, 0.0), columnspacing=1.0)
    save(fig, "figS5_time_to_exclusion")


@figure("figS6_models_by_design", "All models and baselines by label design: AUROC and AUPRC lift with 95% CIs.",
        ["a-c: AUROC for single-year (A), time-correct (B) and trajectory (B + trajectory) designs",
         "d-f: AUPRC lift for the same designs"])
def figS6(S):
    designs = [d for d in ("A", "B", "Btraj") if any(have(S, d, m) for m in MODELS)]
    if not designs:
        warn("figS6: no designs available")
        return
    ms = [m for m in MODELS + BASELINES if any(have(S, d, m) for d in designs)]
    fig, axes = plt.subplots(2, len(designs), figsize=(W_FULL, 4.8), sharey=True, squeeze=False)
    for ci, d in enumerate(designs):
        for ri, (met, lab, ref) in enumerate((("auroc", "AUROC", 0.5), ("lift", "AUPRC lift", 1.0))):
            ax = axes[ri, ci]
            for i, m in enumerate(ms):
                if not have(S, d, m):
                    continue
                v, lo, hi = value_ci(metric_row(S, d, m), met)
                dot(ax, 0, i, v, lo, hi, m)
            ax.axvline(ref, color=fs.GREY, lw=0.7, ls=(0, (1, 2)))
            ax.set_xlabel(lab)
            if ri == 0:
                ax.set_title(DESIGN_LABEL.get(d, d), fontsize=8, loc="left")
            if ci == 0:
                _grid_rows(ax, [MODEL_LABEL[m] for m in ms])
            else:
                ax.set_ylim(len(ms) - 0.5, -0.5)
                ax.grid(axis="y", visible=False)
    for ax, l in zip(axes.ravel(), "abcdef"):
        panel(ax, l, -0.12 if ax in axes[:, 1:].ravel() else -0.75, 1.04)
    fig.tight_layout()
    save(fig, "figS6_models_by_design")


# ----------------------------------------------------------------------------- driver

def archive_stale():
    """Move aggregate figures from the first version into figures/archive (never deleted)."""
    arch = FIGDIR / "archive"
    for p in sorted(FIGDIR.glob("fig_*")):
        arch.mkdir(exist_ok=True)
        shutil.move(str(p), str(arch / p.name))
        print("archived", p.name)


def write_manifest(done):
    lines = ["# Figure manifest", "",
             "Generated by `code/make_figures.py`; every number drawn comes from the result files or from `numbers.tex` keys.", "",
             "| Figure | Message | Panels |", "|---|---|---|"]
    for name in done:
        fn = FIGS[name]
        lines.append(f"| `{name}` | {fn.message} | " + "<br>".join(fn.panels) + " |")
    lines += ["", "Palette: Okabe-Ito, one colour and marker per model family; baselines grey with their own marker; open marker = trajectory or "
              "alternative arm. Panels are labelled a, b, c. Cells with fewer than 11 flagged prescribers are shown as `<11`.", ""]
    text = rio.us("\n".join(lines))
    (FIGDIR / "figures_manifest.md").write_text(text, encoding="utf-8")
    mf = rio.MANDIR / "figures"
    mf.mkdir(parents=True, exist_ok=True)
    (mf / "figures_manifest.md").write_text(text, encoding="utf-8")


def main():
    def extra(ap):
        ap.add_argument("figures", nargs="*", help="figure names (default: all)")
        ap.add_argument("--no-archive", action="store_true")
    a = rio.configure(extra=extra)
    fs.apply()
    S = load_summaries("partd")
    if S.get("metrics") is None:
        warn("no summary_shared.csv for Part D; nothing to draw")
        return
    want = [n for n in FIGS if not a.figures or any(n.startswith(x) for x in a.figures)]
    done = []
    for name in want:
        try:
            FIGS[name](S)
            done.append(name)
        except Exception as e:  # noqa: BLE001 - keep going so one missing input does not stop the rest
            warn(f"{name} failed: {e!r}")
            traceback.print_exc(limit=4)
    if not a.figures:
        write_manifest(done)
        if not a.no_archive:
            archive_stale()


if __name__ == "__main__":
    main()
