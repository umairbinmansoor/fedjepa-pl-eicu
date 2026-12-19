"""Downstream stage. One job = (horizon, regime, fold).

Each hospital labels a random fraction of its own training stays (natural
prevalence; five fractions, three draws each). Every condition is fitted on
those labelled subsets only and scored on the held-out fold, whose stays
belong to the same simulated hospitals. Predictions are saved for pooled,
paired analysis.

Conditions (key prefix)
  probe:<rep>     federated logistic regression on a frozen representation
  pl:<rep>        the same probe retrained on labelled + pseudo-labelled stays
                  (view-consistent federated pseudo-labelling, Section 2 of the paper)
  local_lr:raw, local_xgb:raw     each hospital alone on its own labels
  cen_lr:raw, cen_xgb:raw         labels pooled at one site (not private)
  lp_local:raw                    label spreading within each hospital
  stu:<rep>                       cross-representation student: federated LR on raw
                                  descriptors trained on labels + pseudo-labels from <rep>
                                  (stu0.1:, stu0.3: at other rho; stuxgb: local XGBoost)
  ft:<rep>, ft:scratch            federated fine-tuning of the TCN (+ head)
  plft:<rep>                      federated fine-tuning on labelled + pseudo-labelled
  iforest, lof, fedpca            label-free anomaly scores
`rep` is raw (pooled descriptors) or a pretrained encoder name.
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

FRACS = [0.03, 0.06, 0.12, 0.25, 1.0]
N_DRAWS = 3
N_VIEWS = 8
VIEW_DROP = 0.2
RHO = 0.5        # fraction of the federation's unlabelled stays given a pseudo-label
W_PL = 0.5       # loss weight of a pseudo-labelled stay relative to a labelled one
ENCODERS = {     # name -> (pretext, algo, schedule suffix); regime is the job's
    "jepa_cen": ("jepa", "central", ""), "jepa_avg": ("jepa", "fedavg", ""), "jepa_prox": ("jepa", "fedprox", ""),
    "jepa_adam": ("jepa", "fedadam", ""), "jepa_ln": ("jepa", "fedln", ""), "jepa_ema": ("jepa", "fedema", ""),
    "jepa_loc": ("jepa", "local", ""), "mae_avg": ("mae", "fedavg", ""), "con_avg": ("contrast", "fedavg", ""),
    # 3 local epochs per round (R40E3): the main schedule for FedAvg pretraining
    "jepa_avg3": ("jepa", "fedavg", "_R40E3"), "mae_avg3": ("mae", "fedavg", "_R40E3"),
    "con_avg3": ("contrast", "fedavg", "_R40E3"),
}
FT_REPS = ["jepa_avg3"]           # encoders fine-tuned federatively (plus scratch)
STU_RHOS = [0.1, 0.3]             # extra rho for the student, for the sensitivity analysis
STU_XGB = ["raw", "jepa_avg3"]    # labellers whose pseudo-labels also train local XGBoost
FT_FRACS = [0.03, 0.12, 1.0]      # fine-tuning is the costly condition; three budgets
FT_ROUNDS, FT_STEPS = 20, 10      # 200 local steps per hospital
if os.environ.get("FEDJEPA_DATA") == "eicu":   # frozen_config v1.0 (real hospitals)
    FRACS = [0.01, 0.03, 0.06, 0.12, 0.25, 1.0]
    ENCODERS = {name: (pt, algo, "_R40E3") for name, (pt, algo) in {
        "jepa_avg3": ("jepa", "fedavg"), "jepa_cen3": ("jepa", "central"), "mae_avg3": ("mae", "fedavg"),
        "con_avg3": ("contrast", "fedavg"), "jepa_prox3": ("jepa", "fedprox"), "jepa_ln3": ("jepa", "fedln")}.items()}
    FT_REPS = []                  # fine-tuning variants dropped; Fed-TCN (ft:scratch) is kept


def label_subset(site_tr, frac, draw, fold, K):
    """Indices (into the training fold) of labelled stays: a random `frac` of
    each hospital's stays, at least two per hospital."""
    if frac >= 1.0:
        return np.arange(len(site_tr))
    rng = np.random.default_rng(10007 * fold + 101 * draw + int(frac * 1000))
    out = []
    for k in range(K):
        idx = np.where(site_tr == k)[0]
        out.append(rng.choice(idx, max(2, int(round(frac * len(idx)))), replace=False))
    return np.sort(np.concatenate(out))


# ---------------------------------------------------------------- federated LR
def fed_logreg(F, y, w, site, K, C=1.0, max_rounds=200, seed=0):
    """Federated logistic regression by gradient aggregation (FedSGD) with a
    server-side L-BFGS optimiser: each communication round, every site
    returns the gradient of its weighted local loss and the server sums them.
    The problem is convex, so this reaches the pooled optimum; the L2 penalty
    matches sklearn's C on the federation's labelled total. F is
    pre-standardised. Returns (W, b)."""
    import torch
    torch.manual_seed(seed)
    F, y, w = torch.from_numpy(F).double(), torch.from_numpy(y).double(), torch.from_numpy(w).double()
    lam = 1.0 / (C * float(w.sum()))
    sites = [torch.from_numpy(np.where(site == k)[0]) for k in range(K)]
    sites = [ik for ik in sites if len(ik)]
    Wb = torch.zeros(F.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([Wb], lr=1, max_iter=max_rounds, tolerance_grad=1e-7, tolerance_change=1e-10,
                            history_size=20, line_search_fn="strong_wolfe")
    Wsum = w.sum()

    def closure():
        opt.zero_grad()
        loss = 0.5 * lam * (Wb[:-1] ** 2).sum()
        for ik in sites:  # one term per site; only its gradient would travel
            z = F[ik] @ Wb[:-1] + Wb[-1]
            loss = loss + (w[ik] * torch.nn.functional.binary_cross_entropy_with_logits(
                z, y[ik], reduction="none")).sum() / Wsum
        loss.backward()
        return loss

    opt.step(closure)
    Wb = Wb.detach().numpy()
    return Wb[:-1], Wb[-1]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fed_standardise(F, idx):
    """Mean/SD from the federation's training stays (exact aggregate of
    per-site sums), applied everywhere."""
    mu, sd = F[idx].mean(0), F[idx].std(0) + 1e-6
    return lambda A: (A - mu) / sd


# ------------------------------------------------------- pseudo-labelling core
def pseudo_label(p_views, lab_mask, pi_hat, rho=RHO):
    """View-consistent pseudo-labels for the unlabelled training stays.

    p_views: [M, n_tr] probe probabilities under M corrupted views. A stay's
    score is its mean over views; positives are ranked by the pessimistic
    bound mean - SD, negatives by mean + SD, so stays whose prediction
    changes when variables are hidden are labelled last. Thresholds are
    federation-wide quantiles: the top rho*pi_hat of unlabelled stays become
    positive and the bottom rho*(1-pi_hat) negative. In deployment the
    server needs only each site's histogram of bounds, not the stays.
    Returns (idx, labels, mean score) with idx into the training fold."""
    mean, sd = p_views.mean(0), p_views.std(0)
    U = np.where(~lab_mask)[0]
    n_pos = int(round(rho * pi_hat * len(U)))
    n_neg = int(round(rho * (1 - pi_hat) * len(U)))
    lo, hi = mean[U] - sd[U], mean[U] + sd[U]
    pos = U[np.argsort(-lo)[:n_pos]]
    neg = U[np.argsort(hi)[:n_neg]]
    neg = np.setdiff1d(neg, pos)
    idx = np.concatenate([pos, neg])
    lab = np.concatenate([np.ones(len(pos), int), np.zeros(len(neg), int)])
    return idx, lab, mean


# ------------------------------------------------------------------ the job
def run_job(job):
    horizon, regime, fold, cfg = job
    import torch
    torch.set_num_threads(1)
    from sklearn.ensemble import IsolationForest
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.semi_supervised import LabelSpreading
    from sklearn.metrics import average_precision_score
    from xgboost import XGBClassifier

    from common import EICU, RES, pre_path, prepare
    from fl import device
    from data import pool
    from fl import fed_train
    from models import Classifier, TCNEncoder, encode
    from pretext import ENC_KW

    tag = f"h{horizon}_{regime}_f{fold}"
    out_dir = os.path.join(RES, "down_ext" if os.environ.get("FEDJEPA_EXTERNAL") else "down")
    os.makedirs(out_dir, exist_ok=True)
    final = os.path.join(out_dir, f"preds_{tag}.npz")
    partial = os.path.join(out_dir, f"partial_{tag}.npz")
    if os.path.exists(final):
        return tag + " (exists)"
    logf = open(os.path.join(out_dir, f"log_{tag}.txt"), "a")

    def log(msg):
        logf.write(msg + "\n")
        logf.flush()

    t0 = time.time()
    P = prepare(horizon, fold, regime)
    Z, m, y, subj, tr, te, site, K = P["Z"], P["m"], P["y"], P["subj"], P["tr"], P["te"], P["site"], P["K"]
    s_tr, s_te = site[tr], site[te]
    log(f"{tag}: train {len(tr)} ({y[tr].sum()} pos) test {len(te)} ({y[te].sum()} pos)")

    # ---- representations: full stays, plus corrupted views of training stays
    # M corrupted views of the training stays, identical for every representation;
    # only the variable-drop masks are stored and each view is built on use
    gen = torch.Generator().manual_seed(1234 + fold)
    n_var = Z.shape[-1] // 6
    keeps = (torch.rand(N_VIEWS, len(tr), n_var, generator=gen) >= VIEW_DROP).numpy()
    keeps = np.repeat(keeps, 6, axis=2)

    def views(v, rows=slice(None)):
        return Z[tr][rows] * keeps[v][rows][:, None, :]

    reps, rep_views = {}, {}
    reps["raw"] = pool(Z, m)
    rep_views["raw"] = np.stack([pool(views(v), m[tr]) for v in range(N_VIEWS)])

    def load_enc(sd):
        enc = TCNEncoder(Z.shape[-1], **ENC_KW)
        enc.load_state_dict(sd)
        return enc

    for name, (pretext, algo, suffix) in ENCODERS.items():
        path = pre_path(horizon, pretext, algo, "none" if algo == "central" and not EICU else regime, fold)
        path = path.replace(".pt", suffix + ".pt")
        if not os.path.exists(path):
            log(f"  missing {path}; skipping {name}")
            continue
        st = torch.load(path, weights_only=False, map_location="cpu")
        if "personal" in st:  # each stay is represented by its own hospital's encoder
            R = np.zeros((len(y), 2 * ENC_KW["latent"]), np.float32)
            RV = np.zeros((N_VIEWS, len(tr), R.shape[1]), np.float32)
            for k in range(K):
                enc = load_enc(st["personal"][k])
                ik = np.where(site == k)[0]
                R[ik] = encode(enc, Z[ik], m[ik])
                jk = np.where(s_tr == k)[0]
                for v in range(N_VIEWS):
                    RV[v, jk] = encode(enc, views(v, jk), m[tr][jk])
            reps[name], rep_views[name] = R, RV
            if name == "jepa_ln":
                reps["_enc_" + name] = None
        else:
            enc = load_enc(st["glob"])
            reps[name] = encode(enc, Z, m)
            rep_views[name] = np.stack([encode(enc, views(v), m[tr]) for v in range(N_VIEWS)])
            reps["_enc_" + name] = st["glob"]
    log(f"  encoded {sum(1 for k in reps if not k.startswith('_'))} representations {time.time() - t0:.0f}s")

    # ---- label-free anomaly baselines (do not depend on the label budget)
    preds, plq = {}, {}
    if os.path.exists(partial):
        with np.load(partial, allow_pickle=True) as d:
            preds = {str(k): p for k, p in zip(d["keys"], d["P"])}
            plq = d["plq"].item()
        log(f"  resumed {len(preds)} predictions")

    def save_partial():
        np.savez(partial + ".tmp.npz", keys=np.array(list(preds)), P=np.stack(list(preds.values())),
                 plq=np.array(plq, dtype=object))
        os.replace(partial + ".tmp.npz", partial)

    Fr = reps["raw"]
    std_raw = fed_standardise(Fr, tr)
    Rtr_s, Rte_s = std_raw(Fr[tr]), std_raw(Fr[te])
    if "iforest|0|0" not in preds and not EICU:  # anomaly baselines dropped for eICU
        p_if, p_lof, p_pca = np.zeros(len(te)), np.zeros(len(te)), np.zeros(len(te))
        for k in range(K):
            a, b = tr[s_tr == k], np.where(s_te == k)[0]
            if len(b) == 0:
                continue
            sc = StandardScaler().fit(Fr[a])
            p_if[b] = -IsolationForest(n_estimators=200, random_state=fold).fit(sc.transform(Fr[a])) \
                .score_samples(sc.transform(Fr[te][b]))
            p_lof[b] = -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(sc.transform(Fr[a])) \
                .score_samples(sc.transform(Fr[te][b]))
        # federated PCA: exact from aggregated covariance; anomaly = reconstruction error
        std = fed_standardise(Fr, tr)
        A = std(Fr[tr])
        cov = A.T @ A / len(A)
        ev, evec = np.linalg.eigh(cov)
        nc = int(np.searchsorted(np.cumsum(ev[::-1]) / ev.sum(), 0.9)) + 1
        Vp = evec[:, ::-1][:, :nc]
        B = std(Fr[te])
        p_pca = ((B - B @ Vp @ Vp.T) ** 2).sum(1)
        preds["iforest|0|0"], preds["lof|0|0"], preds["fedpca|0|0"] = p_if, p_lof, p_pca
        save_partial()

    # ---- label budgets
    for frac in cfg["fracs"]:
        for draw in range(1 if frac >= 1.0 else cfg["draws"]):
            key = f"{frac}|{draw}"
            if f"cen_xgb:raw|{key}" in preds and (frac not in cfg["ft_fracs"] or f"ft:scratch|{key}" in preds):
                continue
            L = label_subset(s_tr, frac, draw, fold, K)  # into tr
            lab_mask = np.zeros(len(tr), bool)
            lab_mask[L] = True
            yl, sl = y[tr][L], s_tr[L]
            pi_hat = yl.mean()

            for rep in [r for r in reps if not r.startswith("_")]:
                std = fed_standardise(reps[rep], tr)
                Ftr, Fte = std(reps[rep][tr]), std(reps[rep][te])
                if rep == "jepa_loc":  # no collaboration: each site's own probe on its own encoder
                    p = np.zeros(len(te))
                    for k in range(K):
                        a, b = L[sl == k], np.where(s_te == k)[0]
                        Wk, bk = fed_logreg(Ftr[a], y[tr][a], np.ones(len(a)), np.zeros(len(a), int), 1)
                        p[b] = sigmoid(Fte[b] @ Wk + bk)
                    preds[f"probe:{rep}|{key}"] = p
                    continue
                W, b = fed_logreg(Ftr[L], yl, np.ones(len(L)), sl, K)
                preds[f"probe:{rep}|{key}"] = sigmoid(Fte @ W + b)
                if frac >= 1.0:
                    continue
                # pseudo-labels from view-consistent probe scores
                pv = sigmoid(std(rep_views[rep]) @ W + b)
                idx, lab, mean = pseudo_label(pv, lab_mask, pi_hat, rho=cfg["rho"])
                U = ~lab_mask
                yt = y[tr]
                pos, neg = idx[lab == 1], idx[lab == 0]
                plq[f"{rep}|{key}"] = dict(
                    n_pos=len(pos), n_neg=len(neg), prec_pos=float(yt[pos].mean()) if len(pos) else np.nan,
                    npv_neg=float(1 - yt[neg].mean()) if len(neg) else np.nan,
                    recall_pos=float(yt[pos].sum() / max(yt[U].sum(), 1)),
                    auprc_unl=float(average_precision_score(yt[U], mean[U])), prev_unl=float(yt[U].mean()))
                Ia = np.concatenate([L, idx])
                ya = np.concatenate([yl, lab])
                wa = np.concatenate([np.ones(len(L)), np.full(len(idx), cfg["w_pl"])])
                W2, b2 = fed_logreg(Ftr[Ia], ya, wa, s_tr[Ia], K)
                preds[f"pl:{rep}|{key}"] = sigmoid(Fte @ W2 + b2)
                # cross-representation student: the same pseudo-labels train a
                # federated LR on the raw descriptors, a different view of the stay
                W3, b3 = fed_logreg(Rtr_s[Ia], ya, wa, s_tr[Ia], K)
                preds[f"stu:{rep}|{key}"] = sigmoid(Rte_s @ W3 + b3)
                for r2 in STU_RHOS:
                    i2, l2, _ = pseudo_label(pv, lab_mask, pi_hat, rho=r2)
                    I2 = np.concatenate([L, i2])
                    w2 = np.concatenate([np.ones(len(L)), np.full(len(i2), cfg["w_pl"])])
                    W4, b4 = fed_logreg(Rtr_s[I2], np.concatenate([yl, l2]), w2, s_tr[I2], K)
                    preds[f"stu{r2}:{rep}|{key}"] = sigmoid(Rte_s @ W4 + b4)
                if rep in STU_XGB:  # each hospital's XGBoost on its own labels + pseudo-labels
                    p = np.full(len(te), pi_hat)
                    for k in range(K):
                        sel = s_tr[Ia] == k
                        a, bk, yk, wk = Ia[sel], np.where(s_te == k)[0], ya[sel], wa[sel]
                        if 0 < yk.sum() < len(yk):
                            m_ = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, n_jobs=1,
                                               eval_metric="logloss", verbosity=0,
                                               scale_pos_weight=(wk * (1 - yk)).sum() / max((wk * yk).sum(), 1e-9))
                            p[bk] = m_.fit(Fr[tr][a], yk, sample_weight=wk).predict_proba(Fr[te][bk])[:, 1]
                        else:
                            p[bk] = yk.mean()
                    preds[f"stuxgb:{rep}|{key}"] = p
                if FT_REPS and rep == FT_REPS[0] and frac in cfg["ft_fracs"]:
                    reps["_pl_" + key] = (Ia, ya, wa)

            # raw-descriptor baselines: local only, pooled (non-private), label spreading
            def lr():
                return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))

            def xgb(yy):
                return XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, n_jobs=1,
                                     scale_pos_weight=(len(yy) - yy.sum()) / max(yy.sum(), 1),
                                     eval_metric="logloss", verbosity=0)

            Ftr_raw, Fte_raw = Fr[tr], Fr[te]
            p_lr, p_xgb, p_lp = (np.full(len(te), pi_hat) for _ in range(3))
            for k in range(K):
                a, b = L[sl == k], np.where(s_te == k)[0]
                ya_ = y[tr][a]
                if 0 < ya_.sum() < len(ya_):  # a site with one class can only predict its prevalence
                    p_lr[b] = lr().fit(Ftr_raw[a], ya_).predict_proba(Fte_raw[b])[:, 1]
                    p_xgb[b] = xgb(ya_).fit(Ftr_raw[a], ya_).predict_proba(Fte_raw[b])[:, 1]
                else:
                    p_lr[b] = p_xgb[b] = ya_.mean()
                # label spreading over the site's own labelled + unlabelled stays
                ak = np.where(s_tr == k)[0]
                if ya_.sum() > 0 and frac < 1.0 and not EICU:  # label spreading dropped for eICU
                    sc = StandardScaler().fit(Ftr_raw[ak])
                    yy = np.full(len(ak), -1)
                    yy[np.isin(ak, a)] = y[tr][ak[np.isin(ak, a)]]
                    ls = LabelSpreading(kernel="knn", n_neighbors=10, alpha=0.2, max_iter=100)
                    ls.fit(sc.transform(Ftr_raw[ak]), yy)
                    # stays with no labelled neighbour get NaN; fall back to the site's prevalence
                    p_lp[b] = np.nan_to_num(ls.predict_proba(sc.transform(Fte_raw[b]))[:, 1], nan=ya_.mean())
                else:
                    p_lp[b] = p_lr[b]
            preds[f"local_lr:raw|{key}"], preds[f"local_xgb:raw|{key}"] = p_lr, p_xgb
            preds[f"lp_local:raw|{key}"] = p_lp
            if 0 < yl.sum() < len(yl):
                preds[f"cen_lr:raw|{key}"] = lr().fit(Ftr_raw[L], yl).predict_proba(Fte_raw)[:, 1]
                preds[f"cen_xgb:raw|{key}"] = xgb(yl).fit(Ftr_raw[L], yl).predict_proba(Fte_raw)[:, 1]
            else:  # one class in the whole federation's labels: only the prevalence can be predicted
                preds[f"cen_lr:raw|{key}"] = preds[f"cen_xgb:raw|{key}"] = np.full(len(te), yl.mean())
            save_partial()
            log(f"  {key}: labelled {len(L)} ({yl.sum()} pos) probes/PL done {time.time() - t0:.0f}s")

            # ---- federated fine-tuning (costly; restricted budgets)
            if frac not in cfg["ft_fracs"]:
                continue
            pw = float((len(yl) - yl.sum()) / max(yl.sum(), 1))

            def ft_run(init_sd, I, yy, ww, seed):
                Xt, Vt = torch.from_numpy(Z[tr][I]), torch.from_numpy(m[tr][I])
                Yt, Wt = torch.from_numpy(yy).float(), torch.from_numpy(ww).float()
                cd = [dict(x=Xt[s_tr[I] == k], v=Vt[s_tr[I] == k], y=Yt[s_tr[I] == k], w=Wt[s_tr[I] == k])
                      for k in range(K)]

                def make():
                    enc = TCNEncoder(Z.shape[-1], **ENC_KW)
                    if init_sd is not None:
                        enc.load_state_dict(init_sd)
                    return Classifier(enc)

                def loss_fn(mod, bt, g):
                    lo = torch.nn.functional.binary_cross_entropy_with_logits(
                        mod(bt["x"], bt["v"]), bt["y"], pos_weight=torch.tensor(pw, device=bt["y"].device), reduction="none")
                    return (lo * bt["w"]).sum() / bt["w"].sum()

                # encoder lr 1e-4 when pretrained, 1e-3 from scratch; head 1e-3 (BioBIS)
                lr_enc = 1e-4 if init_sd is not None else 1e-3

                def groups(mod):
                    return [{"params": mod.enc.parameters(), "lr": lr_enc},
                            {"params": mod.head.parameters(), "lr": 1e-3}]

                glob, _, _ = fed_train(make, loss_fn, cd, rounds=FT_ROUNDS, local_steps=FT_STEPS, bs=64,
                                       weight_decay=0.01, algo="fedavg", seed=seed, warmup=0.0,
                                       groups=groups)
                glob.eval()
                with torch.no_grad():
                    dev = next(glob.parameters()).device
                    return np.concatenate([torch.sigmoid(glob(torch.from_numpy(Z[te[i:i + 4096]]).to(dev),
                                                              torch.from_numpy(m[te[i:i + 4096]]).to(dev))).cpu().numpy()
                                           for i in range(0, len(te), 4096)])

            ones = np.ones(len(L))
            if f"ft:scratch|{key}" not in preds:
                for rep in FT_REPS:
                    if "_enc_" + rep not in reps:
                        continue
                    preds[f"ft:{rep}|{key}"] = ft_run(reps["_enc_" + rep], L, yl, ones, draw)
                    if "_pl_" + key in reps:
                        Ia, ya, wa = reps["_pl_" + key]
                        preds[f"plft:{rep}|{key}"] = ft_run(reps["_enc_" + rep], Ia, ya, wa, draw)
                preds[f"ft:scratch|{key}"] = ft_run(None, L, yl, ones, draw)
                save_partial()
                log(f"  {key}: fine-tuning done {time.time() - t0:.0f}s")

    np.savez_compressed(final, te=te, y=y[te], subj=subj[te], site=s_te, keys=np.array(list(preds)),
                        P=np.stack([preds[k] for k in preds]), plq=np.array(plq, dtype=object))
    log(f"done {time.time() - t0:.0f}s")
    return tag


if __name__ == "__main__":
    from partition import REGIMES
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[0])
    ap.add_argument("--regimes", nargs="+", default=REGIMES)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--fracs", type=float, nargs="+", default=FRACS)
    ap.add_argument("--ft_fracs", type=float, nargs="+", default=FT_FRACS)
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    ap.add_argument("--rho", type=float, default=RHO)
    ap.add_argument("--w_pl", type=float, default=W_PL)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    cfg = dict(fracs=a.fracs, ft_fracs=a.ft_fracs, draws=a.draws, rho=a.rho, w_pl=a.w_pl)
    from common import EICU, build_cache
    for h in ([] if EICU else a.horizons):
        build_cache(h)
    js = [(h, r, f, cfg) for h in a.horizons for f in a.folds for r in a.regimes]
    with Pool(a.procs) as p:
        for t in p.imap_unordered(run_job, js):
            print("finished", t, flush=True)
