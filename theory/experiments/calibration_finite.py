"""Finite-sample calibration guarantees (Proposition "Finite-sample calibration"), synthetic check P10.

Setting of P8: y = S x + eps, m = 10, n = 3, process variances gamma = (400, 100, 25), sigma = 1. The residual subspace
and the whitening are fitted on N samples; the threshold is the conformal order statistic of N held-out statistics,
k = ceil((N + 1)(1 - nu)).

(a) Stationary level. Given the calibration, the level L = P(T > c | calibration) is Beta(N + 1 - k, k) distributed
    for any fitted model and any continuous noise law; E L <= nu. Checked: mean and 95 % quantile of L.
(b) Operating shift of D_k calibration sd along process direction k (displacement d_k = D_k sqrt(gamma_k + sigma^2)).
    With f = ||Sigma^{-1/2} Sigma_hat Sigma^{-1/2} - I|| the relative calibration error, the whitened leak obeys
        lambda <= f^2 (1 + f) / (1 - f)^2 * ( sum_k D_k (1 + sigma^2/gamma_k) / (1 - f sigma^2/gamma_k) )^2
    deterministically, and for Gaussian data f <= 2 e + e^2, e = sqrt(m/(N - 1)) + t/sqrt(N - 1), with probability
    >= 1 - 2 exp(-t^2/2). Checked: the inequality in every run (oracle f), the high-probability bound against the
    95 % quantile of the realised lambda, and against the first-order law of Proposition 3, lam1 * chi2_r / r.
Writes calibration_finite.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(1)
m, n, NU, REP, NT, DELTA = 10, 3, 0.05, 500, 20000, 0.05
r = m - n
U = np.linalg.svd(rng.normal(size=(m, n)), full_matrices=False)[0]
gam = np.array([400.0, 100.0, 25.0])
Sig = U @ np.diag(gam) @ U.T + np.eye(m)
ev, EV = np.linalg.eigh(Sig)
Sig_mh = EV @ np.diag(ev ** -0.5) @ EV.T
SHIFTS = {"weak": np.array([0.0, 0.0, 10.0]), "all": np.array([10.0, 10.0, 10.0])}


def sample(N, shift=None):
    X = rng.normal(size=(N, n)) * np.sqrt(gam)
    if shift is not None:
        X = X + shift * np.sqrt(gam + 1)
    return X @ U.T + rng.normal(size=(N, m))


def bound(f, D):
    return f ** 2 * (1 + f) / (1 - f) ** 2 * np.sum(D * (1 + 1 / gam) / (1 - f / gam)) ** 2


out = {"m": m, "n": n, "gamma": gam.tolist(), "nu": NU, "delta": DELTA, "rows": []}
for N in [300, 1000, 3000, 10000]:
    k = int(np.ceil((N + 1) * (1 - NU)))
    L, Lsh, lam, fs, viol = [], {s: [] for s in SHIFTS}, {s: [] for s in SHIFTS}, [], {s: 0 for s in SHIFTS}
    Yt0 = sample(NT)
    for _ in range(REP):
        Y = sample(N)
        mu = Y.mean(0)
        C = np.cov(Y.T)
        f = np.linalg.norm(Sig_mh @ C @ Sig_mh - np.eye(m), 2)
        fs.append(f)
        e, V = np.linalg.eigh(C)
        P = np.eye(m) - V[:, -n:] @ V[:, -n:].T
        ew, Wb = np.linalg.eigh(P @ C @ P)
        W = Wb[:, -r:] / np.sqrt(ew[-r:])
        T = lambda Z: (((Z - mu) @ W) ** 2).sum(1)
        c = np.sort(T(sample(N)))[k - 1]
        L.append((T(Yt0) > c).mean())
        for s, D in SHIFTS.items():
            dvec = U @ (D * np.sqrt(gam + 1))
            lr = float(((dvec @ W) ** 2).sum())
            lam[s].append(lr)
            viol[s] += lr > bound(f, D) * (1 + 1e-9)
            Lsh[s].append((T(Yt0 + dvec) > c).mean())
    L, fs = np.array(L), np.array(fs)
    t = np.sqrt(2 * np.log(2 / DELTA))
    eps = np.sqrt(m / (N - 1)) + t / np.sqrt(N - 1)
    f_hp = 2 * eps + eps ** 2
    row = dict(N=N, k=k, level_mean=float(L.mean()), level_q95=float(np.quantile(L, 1 - DELTA)),
               beta_mean=float((N + 1 - k) / (N + 1)), beta_q95=float(stats.beta.ppf(1 - DELTA, N + 1 - k, k)),
               f_q95=float(np.quantile(fs, 1 - DELTA)), f_hp=float(f_hp), shifts={})
    for s, D in SHIFTS.items():
        lam1 = r * np.sum(D ** 2 * (1 + 1 / gam) ** 2) / N              # Proposition 3 (mean)
        lv = np.array(lam[s])
        q_beta = stats.chi2.isf(row["beta_q95"], r)                      # threshold at the Beta-quantile level
        row["shifts"][s] = dict(
            D=D.tolist(), lam_q95=float(np.quantile(lv, 1 - DELTA)), lam_mean=float(lv.mean()),
            lam_first_order_mean=float(lam1), lam_first_order_q95=float(lam1 * stats.chi2.ppf(1 - DELTA, r) / r),
            lam_bound_hp=float(bound(f_hp, D)) if f_hp < 1 else None, violations=int(viol[s]),
            level_q95=float(np.quantile(Lsh[s], 1 - DELTA)), level_mean=float(np.mean(Lsh[s])),
            level_bound_hp=float(stats.ncx2.sf(q_beta, r, bound(f_hp, D))) if f_hp < 1 else None)
    out["rows"].append(row)
    print(json.dumps(row), flush=True)
(HERE / "calibration_finite.json").write_text(json.dumps(out, indent=1))
