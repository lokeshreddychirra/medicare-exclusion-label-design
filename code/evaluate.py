"""Metrics, fast Poisson bootstrap, calibration, label-family and fairness summaries.

The bootstrap is a Poisson(1)-weight bootstrap. For ranking metrics only the positives'
ranks matter, so negative weights are drawn per gap between consecutive positives
(sum of g Poisson(1) = Poisson(g)), which makes 1000 resamples of a 1.3M-row test year cheap.
Paired comparisons (aggregate.py) use shared row-level Poisson weights.
No identifiers are handled here: inputs are scores, labels, family flags and group codes.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from common import FAMILIES

MIN_CELL = 11  # CMS-style small-cell suppression for top-k group counts


def rank_info(y, s):
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    pos = np.flatnonzero(ys == 1)
    return order, ys, pos


def metrics_from_weights(wp, cn, Nw, ks):
    """wp (B,P) positive weights in rank order; cn (B,P) negative weight ranked above each
    positive; Nw (B,) total negative weight. Returns dict of (B,) arrays."""
    Pw = np.maximum(wp.sum(1), 1)
    cpb = np.cumsum(wp, 1) - wp
    ap = np.zeros(len(Pw))
    for m in range(1, int(wp.max()) + 1):
        ap += ((wp >= m) * (cpb + m) / np.maximum(cpb + m + cn, 1)).sum(1)
    out = {"auprc": ap / Pw, "auroc": (wp * (Nw[:, None] - cn)).sum(1) / (Pw * Nw)}
    for k in ks:
        cnt = np.clip(k - cpb - cn, 0, wp).sum(1)
        out[f"p@{k}"] = cnt / k
        out[f"r@{k}"] = cnt / Pw
    return out


def bootstrap_rank_metrics(y, s, ks, n_boot, rng):
    order, ys, pos = rank_info(y, s)
    P = len(pos)
    if P < 2:
        raise ValueError('need at least 2 positives')
    N = len(y) - P
    gaps = np.diff(np.concatenate([[-1], pos, [len(y)]])) - 1  # negatives before each pos + trailing
    wp = rng.poisson(1.0, (n_boot, P))
    wg = rng.poisson(gaps[None, :].astype(float), (n_boot, P + 1))
    cn = np.cumsum(wg, 1)
    out = metrics_from_weights(np.maximum(wp, 0), cn[:, :P], cn[:, -1].astype(float), ks)
    return out, (order, pos)


def point_metrics(y, s, ks):
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    P = int(y.sum())
    out = {"auprc": float(average_precision_score(y, s)), "auroc": float(roc_auc_score(y, s))}
    for k in ks:
        tp = int(ys[:k].sum())
        out[f"p@{k}"] = tp / k
        out[f"r@{k}"] = tp / P
    return out


def calibration(y, p, n_bins=15):
    """Equal-mass bins (prevalence is tiny, equal-width bins would collapse into one)."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, len(edges) - 2)
    nb = len(edges) - 1
    cnt = np.bincount(b, minlength=nb).astype(float)
    sp = np.bincount(b, weights=p, minlength=nb)
    sy = np.bincount(b, weights=y, minlength=nb)
    keep = cnt > 0
    ece = float(np.sum(np.abs(sp - sy)[keep]) / len(y))
    brier = float(np.mean((p - y) ** 2))
    return {"ece": ece, "brier": brier, "bins": {"n": cnt.tolist(), "mean_p": (sp / np.maximum(cnt, 1)).tolist(),
                                                    "mean_y": (sy / np.maximum(cnt, 1)).tolist()}}, (b, nb)


def bootstrap_calibration(y, p, b, nb, n_boot, rng):
    """Poisson bootstrap for ECE and Brier; negatives via normal approximation of weighted sums."""
    isp = y == 1
    P, N = int(isp.sum()), int((~isp).sum())
    pn, bn = p[~isp], b[~isp]
    Nb = np.bincount(bn, minlength=nb).astype(float)
    Sp = np.bincount(bn, weights=pn, minlength=nb)
    Vp = np.bincount(bn, weights=pn ** 2, minlength=nb)
    wp = rng.poisson(1.0, (n_boot, P)).astype(float)
    onehot = np.zeros((P, nb))
    onehot[np.arange(P), b[isp]] = 1
    pos_n = wp @ onehot
    pos_sp = (wp * p[isp][None, :]) @ onehot
    neg_n = rng.poisson(Nb[None, :], (n_boot, nb)).astype(float)
    neg_sp = Sp[None, :] + rng.standard_normal((n_boot, nb)) * np.sqrt(Vp)[None, :]
    n_b = neg_n + pos_n
    tot = n_b.sum(1)
    ece = np.abs(neg_sp + pos_sp - pos_n).sum(1) / tot
    s2, v4 = float((pn ** 2).sum()), float((pn ** 4).sum())
    neg_sq = s2 + rng.standard_normal(n_boot) * np.sqrt(v4)
    brier = (neg_sq + (wp * (1 - p[isp][None, :]) ** 2).sum(1)) / tot
    return {"ece": ece, "brier": brier}


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def fairness(order, meta, ks):
    """Share of top-k flags by group vs base share. Counts < MIN_CELL are suppressed (-1)."""
    out = {}
    for gname, arr in meta.items():
        base = np.bincount(arr - arr.min(), minlength=int(arr.max() - arr.min()) + 1)
        off = int(arr.min())
        g = {"offset": off, "base_n": base.tolist(), "k": {}}
        for k in ks:
            cnt = np.bincount(arr[order[:k]] - off, minlength=len(base))
            tvd = 0.5 * float(np.abs(cnt / k - base / base.sum()).sum())
            sup = np.where((cnt > 0) & (cnt < MIN_CELL), -1, cnt)
            g["k"][str(k)] = {"n": sup.tolist(), "tvd": tvd}
        out[gname] = g
    return out


def evaluate_run(y, score, fam, meta, ks, n_boot, seed, calibrated=True, sens=None):
    y = y.astype(np.int8)
    rng = np.random.default_rng(10_000 + seed)
    res = {"n_test": int(len(y)), "n_pos": int(y.sum()), "prevalence": float(y.mean()), "calibrated": calibrated}
    pm = point_metrics(y, score, ks)
    boot, (order, _) = bootstrap_rank_metrics(y, score, ks, n_boot, rng)
    cal, (b, nb) = calibration(y, score)
    cb = bootstrap_calibration(y, score, b, nb, n_boot, rng)
    boot.update(cb)
    pm["ece"], pm["brier"] = cal["ece"], cal["brier"]
    res["metrics"] = {k: {"value": v, "ci95": ci(boot[k])} for k, v in pm.items()}
    res["reliability"] = cal["bins"]
    fam_res, fam_boot = {}, {}
    for j, f in enumerate(FAMILIES):
        m = (y == 0) | (fam[:, j] == 1)
        yf = (fam[m, j] == 1).astype(np.int8)
        if yf.sum() < 5:
            fam_res[f] = {"n_pos": int(yf.sum())}
            continue
        sf = score[m]
        pf = point_metrics(yf, sf, [500])
        bf, _ = bootstrap_rank_metrics(yf, sf, [500], n_boot, rng)
        fam_res[f] = {"n_pos": int(yf.sum()),
                      **{k: {"value": pf[k], "ci95": ci(bf[k])} for k in ("auprc", "auroc", "r@500")}}
        fam_boot[f] = {k: bf[k] for k in ("auprc", "auroc")}
    res["family"] = fam_res
    res["fairness"] = fairness(order, meta, ks)
    boot_out = {k: v for k, v in boot.items()}
    if sens is not None and sens.sum() > 0:
        # sensitivity: drop prescribers who were validation-year positives (row mask only, no identifiers)
        m = sens == 0
        ys, ss = y[m], score[m]
        if ys.sum() >= 5:
            ps = point_metrics(ys, ss, ks)
            bs, _ = bootstrap_rank_metrics(ys, ss, ks, n_boot, rng)
            res["sensitivity_excl_val_positives"] = {
                "n_test": int(m.sum()), "n_pos": int(ys.sum()), "prevalence": float(ys.mean()),
                "n_excluded": int((~m).sum()), "n_pos_excluded": int(y[~m].sum()),
                "metrics": {k: {"value": v, "ci95": ci(bs[k])} for k, v in ps.items()}}
            for k, v in bs.items():
                boot_out[f"sens_{k}"] = v
    for f, d in fam_boot.items():
        for k, v in d.items():
            boot_out[f"fam_{f}_{k}"] = v
    return res, boot_out
