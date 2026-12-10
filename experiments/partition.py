"""Assign stays to K simulated hospitals.

The cohort comes from one centre, so sites are simulated. All assignment is
by patient, so a patient's stays never span two hospitals. The same rule is
applied to the training and test folds so that every hospital has its own
held-out patients.

  iid    patients shuffled and dealt evenly (stratified by label)
  label  Dirichlet(alpha) class proportions per hospital: prevalence skew
  case   k-means case-mix clusters of physiology and charting intensity;
         each cluster sends a fraction `p_home` of its patients to its home
         hospital and spreads the rest evenly. Size, prevalence and covariates
         all differ, as between real hospitals.
"""
from __future__ import annotations

import numpy as np

K = 5
REGIMES = ["iid", "label", "case"]


def _patient_table(y, subj):
    pats, inv = np.unique(subj, return_inverse=True)
    py = np.zeros(len(pats), dtype=int)
    np.maximum.at(py, inv, y)
    return pats, inv, py


def _iid(py, rng):
    site = np.empty(len(py), dtype=int)
    for c in (0, 1):
        idx = rng.permutation(np.where(py == c)[0])
        site[idx] = np.arange(len(idx)) % K
    return site


def _label(py, rng, props):
    site = np.empty(len(py), dtype=int)
    for c in (0, 1):
        idx = rng.permutation(np.where(py == c)[0])
        cuts = (np.cumsum(props[c])[:-1] * len(idx)).astype(int)
        for k, part in enumerate(np.split(idx, cuts)):
            site[part] = k
    return site


def label_props(rng, alpha=0.5, min_share=0.03):
    """Per-class hospital shares; redrawn until every hospital has a
    non-trivial share of each class, so no site is empty of cases."""
    while True:
        props = rng.dirichlet(alpha * np.ones(K), size=2)
        if props.min() >= min_share:
            return props


def case_features(X, mask):
    """Stay-level case-mix descriptors: mean of each variable's value and
    measurement flag over valid hours, plus observed span; standardised by the caller."""
    w = mask.astype(np.float32)
    mean = np.einsum("ntd,nt->nd", X, w) / np.clip(w.sum(1, keepdims=True), 1, None)  # no N x T x D temporary
    val = mean[:, 0::6]  # variable means
    flg = mean[:, 4::6]  # charting intensity
    return np.concatenate([val, flg, mask.sum(1, keepdims=True)], axis=1)


def assign(regime, y, subj, X=None, mask=None, tr=None, te=None, seed=0, p_home=0.7):
    """Returns hospital index per stay for the whole cohort; fitted on the
    training fold `tr` (clusters, class shares) and applied to `te`."""
    rng = np.random.default_rng(seed)
    site = np.empty(len(y), dtype=int)
    if regime == "case":
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        F = case_features(X, mask)
        sc = StandardScaler().fit(F[tr])
        pca = PCA(10, random_state=seed).fit(sc.transform(F[tr]))
        km = KMeans(K, n_init=10, random_state=seed).fit(pca.transform(sc.transform(F[tr])))
        clus = km.predict(pca.transform(sc.transform(F)))
    else:
        props = label_props(rng) if regime == "label" else None
    for part in (tr, te):
        pats, inv, py = _patient_table(y[part], subj[part])
        if regime == "iid":
            ps = _iid(py, rng)
        elif regime == "label":
            ps = _label(py, rng, props)
        else:
            # a patient's cluster is that of their first stay in this fold
            first = np.zeros(len(pats), dtype=int)
            seen = np.zeros(len(pats), dtype=bool)
            for i, p in enumerate(inv):
                if not seen[p]:
                    first[p], seen[p] = clus[part][i], True
            home = rng.random(len(pats)) < p_home
            ps = np.where(home, first, rng.integers(0, K, len(pats)))
        site[part] = ps[inv]
    return site


def describe(site, y, idx):
    return [(int((site[idx] == k).sum()), int(y[idx][site[idx] == k].sum())) for k in range(K)]
