"""Estimated residual subspace (Proposition "Estimated residual subspace"): level under an operating shift.

Linear model y = S x + eps, m sensors, n latent variables, sigma = 1. The residual subspace is estimated by PCA (k = n)
from N calibration samples; the residual covariance is estimated on the same data and used for whitening; threshold
chi^2_{r,1-nu} (also: noise scale known; threshold on N held-out samples). Test data: operating conditions shifted by D calibration standard deviations along a process
direction (E2). Prediction: noncentrality lambda_leak = r D^2 (1 + sigma^2/gamma)^2 / N, level = E F_r(lambda_leak).
Writes calibration_uncertainty.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0)
m, n, NU, REP, NT = 10, 3, 0.05, 200, 4000
r = m - n
S = rng.normal(size=(m, n))
U, s, Vt = np.linalg.svd(S, full_matrices=False)
gam = np.array([400.0, 100.0, 25.0])          # process variances along the left singular directions (sigma = 1)
q = stats.chi2.isf(NU, r)
out = {"m": m, "n": n, "gamma": gam.tolist(), "rows": []}
for N in [300, 1000, 3000, 10000]:
    for D in [0, 2, 5, 10]:
        lev = []
        for _ in range(REP):
            X = rng.normal(size=(N, n)) * np.sqrt(gam)
            Y = X @ U.T + rng.normal(size=(N, m))
            mu = Y.mean(0)
            ev, V = np.linalg.eigh(np.cov(Y.T))
            P = np.eye(m) - V[:, -n:] @ V[:, -n:].T
            e, W = np.linalg.eigh(np.cov(((Y - mu) @ P).T))
            B = W[:, -r:]                                   # residual basis, noise scale known (sigma = 1)
            W = W[:, -r:] / np.sqrt(e[-r:])                 # residual basis whitened by the estimated covariance
            Xh = rng.normal(size=(N, n)) * np.sqrt(gam)     # held-out healthy data (same size) for the threshold
            Th = ((((Xh @ U.T + rng.normal(size=(N, m))) - mu) @ W) ** 2).sum(1)
            c = np.quantile(Th, 1 - NU)
            Xt = rng.normal(size=(NT, n)) * np.sqrt(gam)
            Xt[:, 2] += D * np.sqrt(gam[2] + 1)            # shift along the weakest process direction
            Yt = Xt @ U.T + rng.normal(size=(NT, m))
            lev.append([((((Yt - mu) @ W) ** 2).sum(1) > q).mean(), ((((Yt - mu) @ B) ** 2).sum(1) > q).mean(),
                        ((((Yt - mu) @ W) ** 2).sum(1) > c).mean()])
        lam = r * D ** 2 * (1 + 1 / gam[2]) ** 2 / N
        # level averaged over the (approximately chi^2-distributed) random leak: lambda ~ lam * chi2_r / r
        z = rng.chisquare(r, 20000) * lam / r
        pred = float(np.mean(stats.ncx2.sf(q, r, np.maximum(z, 1e-12))))
        lev = np.array(lev)
        row = dict(N=N, D=D, level_chi2=float(lev[:, 0].mean()), level_known_sigma=float(lev[:, 1].mean()),
                   level_heldout=float(lev[:, 2].mean()), heldout_q90=float(np.quantile(lev[:, 2], .9)), pred=pred,
                   lam_leak=lam)
        out["rows"].append(row)
        print(row, flush=True)
(HERE / "calibration_uncertainty.json").write_text(json.dumps(out, indent=1))
