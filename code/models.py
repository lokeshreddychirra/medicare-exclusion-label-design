"""Model zoo: logistic regression, LightGBM, MLP, ResNet-MLP, FT-Transformer, nnPU wrapper.

All fit_* functions return a dict with test scores plus bookkeeping. Negatives may be
sub-sampled for training (all positives kept, negatives get importance weights); validation
and test scoring always use the full validation / test year.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

import data as D


# ----------------------------------------------------------------------------- helpers
def neg_subsample(y, target, rng):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if not target or len(neg) <= target:
        return np.arange(len(y)), np.ones(len(y), np.float32)
    keep = np.sort(np.concatenate([pos, rng.choice(neg, int(target), replace=False)]))
    w = np.where(y[keep] == 1, 1.0, len(neg) / float(target)).astype(np.float32)
    return keep, w


class Prep:
    """Standardise (train statistics), NaN -> 0 (missingness is carried by indicator columns)."""

    def fit(self, X):
        sub = X if len(X) <= 500_000 else X[np.random.default_rng(0).choice(len(X), 500_000, replace=False)]
        self.mu = np.nanmean(sub, 0).astype(np.float32)
        self.sd = (np.nanstd(sub, 0) + 1e-6).astype(np.float32)
        self.mu = np.nan_to_num(self.mu)
        return self

    def __call__(self, X):
        Z = (X - self.mu) / self.sd
        np.nan_to_num(Z, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(Z, -8, 8, out=Z).astype(np.float32, copy=False)


def cat_sizes():
    c = D.catalog()
    return [len(c["state"]) + 2, len(c["type"]) + 2, 12]


def chunked(n, size):
    for i in range(0, n, size):
        yield slice(i, min(n, i + size))


def ap(y, s):
    return float(average_precision_score(y, s))


def auc(y, s):
    return float(roc_auc_score(y, s))


# ----------------------------------------------------------------------------- logistic regression
def onehot(C, sizes):
    cols = [np.eye(s, dtype=np.float32)[C[:, j]] for j, s in enumerate(sizes)]
    return np.hstack(cols)


def fit_logreg(train, val, test, cfg, seed, log):
    m = cfg["logreg"]
    rng = np.random.default_rng(seed)
    keep, w = neg_subsample(train.y, cfg["train_neg_target"], rng)
    prep = Prep().fit(train.X[keep])
    sizes = cat_sizes()
    design = lambda X, C: np.hstack([prep(X), onehot(C, sizes)])
    Xtr = design(train.X[keep], train.C[keep])
    best = None
    t0 = time.time()
    for Cc in m["C_grid"]:
        clf = LogisticRegression(C=Cc, solver="lbfgs", max_iter=m["max_iter"])  # default penalty is L2
        clf.fit(Xtr, train.y[keep], sample_weight=w)
        sv = predict_chunks(lambda s_: clf.predict_proba(design(val.X[s_], val.C[s_]))[:, 1], len(val), 100_000)
        a = ap(val.y, sv)
        a_roc = auc(val.y, sv)
        log.info("logreg C=%g val AUPRC=%.4f AUROC=%.4f", Cc, a, a_roc)
        if best is None or a > best[0]:
            best = (a, Cc, clf, a_roc)
    train_s = time.time() - t0
    a, Cc, clf, a_roc = best
    t1 = time.time()
    st = predict_chunks(lambda s_: clf.predict_proba(design(test.X[s_], test.C[s_]))[:, 1], len(test), 100_000)
    return {"score": st, "val_auprc": a, "val_auroc": a_roc, "train_seconds": train_s, "predict_seconds": time.time() - t1,
            "n_params": int(clf.coef_.size + 1), "extra": {"C": Cc, "n_train_rows": int(len(keep))}, "calibrated": True}


def predict_chunks(fn, n, size):
    out = np.empty(n, np.float32)
    for sl in chunked(n, size):
        out[sl] = fn(sl)
    return out


# ----------------------------------------------------------------------------- LightGBM
def _early_stop_cb(lgb, patience, min_rounds, state):
    """Early stopping on the first validation metric (higher is better). Iterations before
    `min_rounds` are never selected as best, so the final model has at least `min_rounds` trees."""
    def cb(env):
        score = env.evaluation_result_list[0][2]
        it = env.iteration
        if it + 1 >= min_rounds and score > state["best"]:
            state["best"], state["it"] = score, it
        if it + 1 >= min_rounds and it - state["it"] >= patience:
            raise lgb.callback.EarlyStopException(state["it"], env.evaluation_result_list)
    cb.order = 30
    return cb


def fit_lightgbm(train, val, test, cfg, seed, log):
    import lightgbm as lgb
    m = dict(cfg["lightgbm"])
    rounds, patience = m.pop("num_boost_round"), m.pop("early_stopping_rounds")
    small_pos, small_min = m.pop("small_val_positives"), m.pop("min_boost_round_small_val")
    # Same selection rule for every design (protocol amendment 7): early stopping on validation
    # AUROC (smoother than AUPRC with ~150 positives) and at least `min_boost_round` trees.
    es_metric, base_min = m.pop("es_metric", "average_precision"), m.pop("min_boost_round", 1)
    val_pos = int(val.y.sum())
    min_rounds = min(max(base_min, small_min if val_pos < small_pos else 1), rounds)
    n_cat = train.C.shape[1]
    ncol = train.X.shape[1]
    cat_idx = list(range(ncol, ncol + n_cat))
    mk = lambda P: np.hstack([P.X, P.C.astype(np.float32)])
    t0 = time.time()
    dtr = lgb.Dataset(mk(train), label=train.y, categorical_feature=cat_idx, free_raw_data=True,
                      params={"max_bin": m.get("max_bin", 255)})
    dva = lgb.Dataset(mk(val), label=val.y, categorical_feature=cat_idx, reference=dtr, free_raw_data=True)
    params = {"objective": "binary", "metric": es_metric, "seed": seed, "bagging_seed": seed,
              "feature_fraction_seed": seed, "verbose": -1, **m}
    evals, state = {}, {"best": -1.0, "it": 0}
    booster = lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva], valid_names=["val"],
                        callbacks=[_early_stop_cb(lgb, patience, min_rounds, state), lgb.record_evaluation(evals),
                                   lgb.log_evaluation(100)])
    train_s = time.time() - t0
    hist = evals["val"][es_metric]
    best_it = state["it"] + 1
    sv_best = booster.predict(mk(val), num_iteration=best_it)
    val_auprc = float(average_precision_score(val.y, sv_best))
    val_auroc = float(roc_auc_score(val.y, sv_best))
    t1 = time.time()
    Xte = mk(test)
    st = booster.predict(Xte, num_iteration=best_it).astype(np.float32)
    pred_s = time.time() - t1
    return {"score": st, "val_auprc": val_auprc, "val_auroc": val_auroc, "train_seconds": train_s, "predict_seconds": pred_s,
            "n_params": int(best_it * (params.get("num_leaves", 31) * 2)),
            "extra": {"best_iteration": int(best_it), "val_positives": val_pos, "min_boost_rounds_enforced": int(min_rounds),
                      "early_stopping_metric": es_metric, "val_es_score": float(hist[best_it - 1]),
                      "rounds_run": len(hist)}, "calibrated": True}


# ----------------------------------------------------------------------------- torch nets
def make_norm(kind, d):
    """'batch' (default, as in the first two grids) or 'layer' (amendment 12b)."""
    if kind == "batch":
        return nn.BatchNorm1d(d)
    if kind == "layer":
        return nn.LayerNorm(d)
    raise ValueError("norm: " + str(kind))


class MLP(nn.Module):
    def __init__(self, n_num, sizes, c):
        super().__init__()
        dims = c["emb_dims"]
        self.embs = nn.ModuleList([nn.Embedding(s, d) for s, d in zip(sizes, dims)])
        h_in, layers = n_num + sum(dims), []
        for h in c["hidden"]:
            layers += [nn.Linear(h_in, h), make_norm(c.get("norm", "batch"), h), nn.ReLU(), nn.Dropout(c["dropout"])]
            h_in = h
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(h_in, 1)

    def forward(self, xn, xc):
        e = [emb(xc[:, j]) for j, emb in enumerate(self.embs)]
        return self.out(self.body(torch.cat([xn] + e, 1))).squeeze(1)


class ResBlock(nn.Module):
    def __init__(self, d, dh, p, norm="batch"):
        super().__init__()
        self.net = nn.Sequential(make_norm(norm, d), nn.Linear(d, dh), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(dh, d), nn.Dropout(p))

    def forward(self, x):
        return x + self.net(x)


class ResNetMLP(nn.Module):
    def __init__(self, n_num, sizes, c):
        super().__init__()
        dims = c["emb_dims"]
        self.embs = nn.ModuleList([nn.Embedding(s, d) for s, d in zip(sizes, dims)])
        self.inp = nn.Linear(n_num + sum(dims), c["width"])
        norm = c.get("norm", "batch")
        self.blocks = nn.Sequential(*[ResBlock(c["width"], c["width"] * 2, c["dropout"], norm) for _ in range(c["blocks"])])
        self.head = nn.Sequential(make_norm(norm, c["width"]), nn.ReLU(), nn.Linear(c["width"], 1))

    def forward(self, xn, xc):
        e = [emb(xc[:, j]) for j, emb in enumerate(self.embs)]
        return self.head(self.blocks(self.inp(torch.cat([xn] + e, 1)))).squeeze(1)


class FTTransformer(nn.Module):
    """Feature tokenizer (per-feature affine map) + CLS token + pre-norm transformer encoder."""

    def __init__(self, n_num, sizes, c):
        super().__init__()
        d = c["d_token"]
        self.W = nn.Parameter(torch.randn(n_num, d) * 0.1)
        self.b = nn.Parameter(torch.zeros(n_num, d))
        self.embs = nn.ModuleList([nn.Embedding(s, d) for s in sizes])
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        layer = nn.TransformerEncoderLayer(d, c["n_heads"], c["d_ff"], c["dropout"], activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, c["n_layers"], enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Dropout(c.get("head_dropout", 0.0)), nn.Linear(d, 1))

    def forward(self, xn, xc):
        tok = xn.unsqueeze(2) * self.W.unsqueeze(0) + self.b.unsqueeze(0)
        ct = torch.stack([emb(xc[:, j]) for j, emb in enumerate(self.embs)], 1)
        h = self.enc(torch.cat([self.cls.expand(len(xn), -1, -1), tok, ct], 1))
        return self.head(h[:, 0]).squeeze(1)


NETS = {"mlp": MLP, "resnet": ResNetMLP, "ft": FTTransformer}


def build_net(kind, n_num, cfg):
    return NETS[kind](n_num, cat_sizes(), cfg[kind])


@torch.no_grad()
def predict_net(net, prep, P, bs, return_logit=False, cols=None, shift=0.0):
    net.eval()
    out = np.empty(len(P), np.float32)
    for sl in chunked(len(P), bs):
        xb = P.X[sl] if cols is None else P.X[sl][:, cols]
        xn = torch.from_numpy(prep(xb))
        xc = torch.from_numpy(P.C[sl])
        z = net(xn, xc)
        if shift:  # prior-shift correction (balanced batches), added on the logit scale
            z = z + shift
        out[sl] = (z if return_logit else torch.sigmoid(z)).numpy()
    return out


def fit_torch(kind, train, val, test, cfg, seed, log, nnpu=None):
    """Weighted-BCE training (nnpu=None) or non-negative PU training (nnpu=dict).

    Optional keys in the model block (defaults keep the original behaviour):
      batch_sampler: "uniform" (shuffled batches, importance-weighted BCE) or "balanced" (half positives
                     drawn with replacement, half negatives from a per-epoch permutation, plain BCE; the
                     test logits are shifted by log(pi/(1-pi)), pi = positive rate of the full training data)
      val_every:     validate every k epochs (overrides eval_every)
      es_metric:     "average_precision" (default) or "auc" for early stopping on validation
      norm:          "batch" (default) or "layer" (MLP / ResNet-MLP normalisation layers; amendment 12b)
      val_every_frac: validate every this fraction of an epoch's steps (0.25 = four checks per epoch; default absent =
                     once per val_every epochs). Patience then counts validation checks, not epochs.
      val_sub_neg:   validate on all validation positives plus this many validation negatives drawn once with
                     np.random.default_rng(777) (the same rows for every configuration and seed). AUROC is unbiased
                     under negative subsampling; the AUPRC of this subset is not comparable with the full set.
                     Returned val_auroc / val_auprc refer to the rows used for validation; extra.val_full_* hold the
                     full-validation values of the restored checkpoint when a subsample is used.
    nnPU (nnpu=dict) reads batch_sampler, val_every, es_metric, val_every_frac and val_sub_neg from the nnpu block first
    (falling back to the backbone block for all but batch_sampler). With batch_sampler "balanced" each step draws bs//2 positives (with
    replacement) and bs//2 unlabelled rows (from a per-epoch permutation); default "uniform" keeps the original
    pos_batch/unl_batch steps. nnPU scores are not probabilities: no logit shift is applied.
    """
    c = cfg[kind]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(cfg.get("threads", 10))
    rng = np.random.default_rng(seed)
    keep, w = neg_subsample(train.y, c.get("train_neg_target", cfg["train_neg_target"]), rng)
    cols = None
    if c.get("features") == "raw":  # raw + missingness indicators only (no peer z-scores): fewer tokens
        spec = D.feature_spec()
        names = D.x_columns(spec)
        cols = np.array([names.index(n) for n in spec["num"] + spec["ind"]])
    Xk = train.X[keep] if cols is None else train.X[keep][:, cols]
    prep = Prep().fit(Xk)
    Xtr = torch.from_numpy(prep(Xk))
    del Xk
    Ctr = torch.from_numpy(train.C[keep])
    ytr = torch.from_numpy(train.y[keep].astype(np.float32))
    wtr = torch.from_numpy(w)
    net = build_net(kind, Xtr.shape[1], cfg)
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    bs, ebs = c["batch_size"], c["eval_batch_size"]
    n = len(ytr)
    sampler = c.get("batch_sampler", "uniform")
    es_metric = c.get("es_metric", "average_precision")
    val_every = c.get("val_every", c.get("eval_every", 1))
    val_frac = c.get("val_every_frac")
    val_sub = c.get("val_sub_neg")
    nn_sampler = "uniform"
    if nnpu:
        nn_sampler = nnpu.get("batch_sampler", "uniform")
        es_metric = nnpu.get("es_metric", es_metric)
        val_every = nnpu.get("val_every", val_every)
        val_frac = nnpu.get("val_every_frac", val_frac)
        val_sub = nnpu.get("val_sub_neg", val_sub)
        if nn_sampler not in ("uniform", "balanced"):
            raise ValueError("nnpu batch_sampler: " + str(nn_sampler))
    nnpu_bal = bool(nnpu) and nn_sampler == "balanced"
    if sampler not in ("uniform", "balanced"):
        raise ValueError("batch_sampler: " + str(sampler))
    if es_metric not in ("average_precision", "auc"):
        raise ValueError("es_metric: " + str(es_metric))
    if val_frac is not None and not 0.0 < float(val_frac) <= 1.0:
        raise ValueError("val_every_frac: " + str(val_frac))
    balanced = sampler == "balanced" and not nnpu
    vset = val  # rows used for validation (checks and model selection)
    if val_sub:
        vneg = np.flatnonzero(val.y == 0)
        if len(vneg) > int(val_sub):
            vsel = np.sort(np.concatenate([np.flatnonzero(val.y == 1),
                                           np.random.default_rng(777).choice(vneg, int(val_sub), replace=False)]))
            vset = val.take(vsel)
    pi_full = float(train.y.mean())  # positive rate before negative subsampling
    shift = float(np.log(pi_full / (1.0 - pi_full))) if balanced else 0.0
    best, best_state, bad, hist, epochs_at = -1.0, None, 0, [], []
    hist_auc, hist_ap = [], []
    ep_train_s, val_eval_s = [], []
    pos_i = torch.nonzero(ytr == 1).squeeze(1)
    unl_i = torch.nonzero(ytr == 0).squeeze(1)
    if nnpu:
        pi = nnpu["prior"]
        bp, bu = nnpu["pos_batch"], nnpu["unl_batch"]
        if nnpu_bal:
            bp = bu = bs // 2
        steps = max(1, len(unl_i) // bu)
    if balanced:
        hb = bs // 2
        steps_b = max(1, len(unl_i) // hb)
    if nnpu:
        n_steps = steps
    elif balanced:
        n_steps = steps_b
    else:
        n_steps = len(range(0, n, bs))
    check_at = set()  # in-epoch step counts (1-based) at which a validation check runs (sub-epoch mode)
    if val_frac is not None:
        every = max(1, int(round(n_steps * float(val_frac))))
        check_at = set(range(every, n_steps + 1, every)) | {n_steps}
    st_ = {"best": -1.0, "bad": 0, "state": None, "vt": 0.0, "stop": False}
    check_pos = []

    def validate(ep, frac, te_):
        """One validation check: scores the validation rows, keeps the best checkpoint, updates patience."""
        tv = time.time()
        sv = predict_net(net, prep, vset, ebs, return_logit=bool(nnpu) or balanced, cols=cols)
        a_ap = ap(vset.y, sv)
        a_auc = auc(vset.y, sv)
        a = a_auc if es_metric == "auc" else a_ap
        dv = time.time() - tv
        st_["vt"] += dv
        val_eval_s.append(dv)
        hist.append(a)
        hist_auc.append(a_auc)
        hist_ap.append(a_ap)
        epochs_at.append(ep + 1)
        check_pos.append(round(ep + frac, 4))
        log.info("%s%s epoch %.2f: val AUROC=%.4f AUPRC=%.4f%s logit sd=%.3f (train so far %.0fs, total %.0fs)", kind,
                 "+nnPU" if nnpu else "", ep + frac, a_auc, a_ap, " [subsample]" if vset is not val else "",
                 float(np.std(sv)), time.time() - te_ - st_["vt"], time.time() - te_)
        if a > st_["best"]:
            st_["best"], st_["bad"], st_["state"] = a, 0, copy.deepcopy(net.state_dict())
        else:
            st_["bad"] += 1
            if st_["bad"] >= c["patience"]:
                st_["stop"] = True

    def tick(ep, k, te_):
        """Sub-epoch validation after step k (1-based); True when patience is exhausted."""
        if k in check_at:
            validate(ep, k / n_steps, te_)
        return st_["stop"]

    t0 = time.time()
    for ep in range(c["epochs"]):
        net.train()
        te = time.time()
        st_["vt"] = 0.0
        if nnpu:
            perm_u = unl_i[torch.randperm(len(unl_i))]
            for s in range(steps):
                ui = perm_u[s * bu:(s + 1) * bu]
                pi_idx = pos_i[torch.randint(len(pos_i), (bp,))]
                zp = net(Xtr[pi_idx], Ctr[pi_idx])
                zu = net(Xtr[ui], Ctr[ui])
                if nnpu["loss"] == "sigmoid":
                    lp_pos, lp_neg, lu_neg = torch.sigmoid(-zp), torch.sigmoid(zp), torch.sigmoid(zu)
                else:  # logistic
                    lp_pos, lp_neg, lu_neg = nn.functional.softplus(-zp), nn.functional.softplus(zp), nn.functional.softplus(zu)
                r_neg = lu_neg.mean() - pi * lp_neg.mean()
                if r_neg.item() >= -nnpu["beta"]:
                    loss = pi * lp_pos.mean() + r_neg
                else:  # non-negative correction: gradient ascent on the negative part
                    loss = -nnpu["gamma"] * r_neg
                opt.zero_grad()
                loss.backward()
                opt.step()
                if tick(ep, s + 1, te):
                    break
        elif balanced:
            perm_n = unl_i[torch.randperm(len(unl_i))]
            for s in range(steps_b):
                b = torch.cat([pos_i[torch.randint(len(pos_i), (hb,))], perm_n[s * hb:(s + 1) * hb]])
                z = net(Xtr[b], Ctr[b])
                loss = nn.functional.binary_cross_entropy_with_logits(z, ytr[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                if tick(ep, s + 1, te):
                    break
        else:
            perm = torch.randperm(n)
            for s, i in enumerate(range(0, n, bs)):
                b = perm[i:i + bs]
                if len(b) >= 2:
                    z = net(Xtr[b], Ctr[b])
                    l = nn.functional.binary_cross_entropy_with_logits(z, ytr[b], reduction="none")
                    loss = (l * wtr[b]).sum() / wtr[b].sum()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                if tick(ep, s + 1, te):
                    break
        tt = time.time() - te - st_["vt"]
        ep_train_s.append(tt)
        if st_["stop"]:
            break
        if val_frac is None:  # one check at the end of every val_every-th epoch (and of the last epoch)
            if (ep + 1) % val_every != 0 and ep != c["epochs"] - 1:
                log.info("%s epoch %d: train %.0fs (no validation this epoch)", kind, ep + 1, tt)
                continue
            validate(ep, 1.0, te)
            if st_["stop"]:
                break
    train_s = time.time() - t0
    net.load_state_dict(st_["state"])
    i_best = int(np.argmax(hist))
    full = {}
    if vset is not val:  # restored checkpoint on the full validation set (reference only)
        sv = predict_net(net, prep, val, ebs, return_logit=bool(nnpu) or balanced, cols=cols)
        full = {"val_full_auroc": auc(val.y, sv), "val_full_auprc": ap(val.y, sv)}
    t1 = time.time()
    st = predict_net(net, prep, test, ebs, return_logit=False, cols=cols, shift=shift)
    pred_s = time.time() - t1
    v3 = {}
    if val_frac is not None or val_sub or c.get("norm", "batch") != "batch":
        v3 = {"norm": c.get("norm", "batch"), "val_every_frac": val_frac, "val_sub_neg": val_sub,
              "n_val_rows_used": int(len(vset)), "n_val_pos_used": int(vset.y.sum()),
              "val_check_epochs": check_pos, "best_check_epoch": check_pos[i_best], **full}
    return {"score": st, "val_auprc": hist_ap[i_best], "val_auroc": hist_auc[i_best], "train_seconds": train_s,
            "predict_seconds": pred_s, "n_params": int(n_params),
            "extra": {"epochs_run": epochs_at[-1], "best_epoch": int(epochs_at[i_best]), "n_train_rows": int(n),
                      "val_history": hist, "epoch_train_seconds": ep_train_s, "val_eval_seconds": val_eval_s, **({"prior": nnpu["prior"]} if nnpu else {}),
                      **({"batch_sampler": "balanced", "es_metric": es_metric, "pi_train": pi_full, "logit_shift": shift,
                          "val_auroc_history": hist_auc, "val_auprc_history": hist_ap} if balanced else {}),
                      **({"batch_sampler": "balanced", "es_metric": es_metric, "pos_batch": bp, "unl_batch": bu,
                          "val_auroc_history": hist_auc, "val_auprc_history": hist_ap} if nnpu_bal else {}), **v3},
            "calibrated": not bool(nnpu)}


def fit_model(name, train, val, test, cfg, seed, log, nnpu_backbone=None, prior_mult=1.0):
    if name == "logreg":
        return fit_logreg(train, val, test, cfg, seed, log)
    if name == "lightgbm":
        return fit_lightgbm(train, val, test, cfg, seed, log)
    if name in NETS:
        return fit_torch(name, train, val, test, cfg, seed, log)
    if name.startswith("nnpu"):
        base = float(train.y.mean())
        n = dict(cfg["nnpu"])
        n["prior"] = min(0.5, base * prior_mult)
        res = fit_torch(nnpu_backbone, train, val, test, cfg, seed, log, nnpu=n)
        res["extra"]["backbone"] = nnpu_backbone
        res["extra"]["prior_mult"] = prior_mult
        return res
    raise ValueError(name)
