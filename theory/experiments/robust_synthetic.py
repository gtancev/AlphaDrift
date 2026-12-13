"""Synthetic robustness of Theorem 6 (reliability) beyond its hypotheses: noise model and fault types.

Linear model y = S x + z + eps, m = 10 sensors, n = 3 latent variables, residual test with the true projection,
alpha = 0.5, nu = 0.05. Ensembles of R runs over a time grid; t50 = first time the ensemble alarm probability
reaches 0.5. Each case has a theory prediction:
  iid          Gaussian iid noise (reference): level nu, t50 from eq. (cert)
  ar1          AR(1) noise, coefficient 0.9 per component: level nu and t50 unchanged; alarms correlated
               (integrated autocorrelation time of the alarm sequence, predicted from bivariate chi^2 pairs)
  hetero       noise sd sigma (1 + 0.5 x1/sd(x1)) (operating-point dependent): level E_x P(chi2_r > q / s(x)^2);
               with local whitening by s(x) the level returns to nu
  t4           multivariate t noise (4 dof, scaled to unit variance): level with chi^2 threshold vs held-out threshold;
               t50 vs certificate solved at the held-out threshold
  intermittent offset ramp present 30 % of the time: alarm prob p F_r(lambda_t) + (1 - p) nu
  pair         two sensors drifting together: certificate with kappa of the combined direction
  gain         gain loss on one sensor: alarm prob E_x F_r((1 - g_t)^2 (s_j' x)^2 kappa_j^2 / sigma^2)
Writes robust_synthetic.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0)
m, n, NU, ALPHA, SIG, R = 10, 3, 0.05, 0.5, 1.0, 400
r = m - n
S = rng.normal(size=(m, n)) * 3
P = np.eye(m) - S @ np.linalg.pinv(S)
B = np.linalg.svd(P)[0][:, :r]                 # orthonormal basis of the residual space
q = stats.chi2.isf(NU, r)
mux, sdx = np.array([5.0, 2.0, 1.0]), np.array([2.0, 1.0, 1.0])
F = lambda lam, c=q: stats.ncx2.sf(c, r, np.maximum(lam, 1e-12))
lam_star = lambda c=q: optimize.brentq(lambda l: F(l, c) - ALPHA, 1e-9, 1e6)
tgrid = np.linspace(0, 20, 401)


def stat(Y, scale=1.0):
    return (((Y @ B) / scale) ** 2).sum(-1) / SIG ** 2


def conditions(shape):
    return mux + sdx * rng.normal(size=shape + (n,))


def t50(p):
    i = np.flatnonzero(p >= ALPHA)
    return float(tgrid[i[0]]) if len(i) else None


def first_cross(pred):
    i = np.flatnonzero(pred >= ALPHA)
    return float(tgrid[i[0]]) if len(i) else None


out = {}
u = np.zeros(m); u[0] = 1.0
kap = np.linalg.norm(P @ u)
v = 0.5

# ---------------------------------------------------------------- iid reference
X = conditions((R, len(tgrid)))
E = SIG * rng.normal(size=(R, len(tgrid), m))
Y0 = X @ S.T + E
Y = Y0 + v * tgrid[None, :, None] * u
out["iid"] = dict(level=float((stat(Y0) > q).mean()), level_theory=NU, t50=t50((stat(Y) > q).mean(0)),
                  t50_theory=float(np.sqrt(lam_star()) * SIG / (v * kap)))

# ---------------------------------------------------------------- AR(1) noise
phi = 0.9
E = np.empty((R, len(tgrid), m))
E[:, 0] = rng.normal(size=(R, m))
for k in range(1, len(tgrid)):
    E[:, k] = phi * E[:, k - 1] + np.sqrt(1 - phi ** 2) * rng.normal(size=(R, m))
Y0 = X @ S.T + SIG * E
A0 = stat(Y0) > q
Y = Y0 + v * tgrid[None, :, None] * u


def tau_int(A, K=200):
    a = A - A.mean()
    c0 = (a * a).mean()
    rho = [(a[:, :-k] * a[:, k:]).mean() / c0 for k in range(1, K)]
    return 0.5 + float(np.sum(rho))


def tau_theory(K=200, M=200000):
    tot = 0.5
    for k in range(1, K):
        z1 = rng.normal(size=(M, r)); z2 = phi ** k * z1 + np.sqrt(1 - phi ** (2 * k)) * rng.normal(size=(M, r))
        a, b = (z1 ** 2).sum(1) > q, (z2 ** 2).sum(1) > q
        rho = ((a & b).mean() - NU ** 2) / (NU * (1 - NU))
        tot += rho
        if rho < 1e-3:
            break
    return float(tot)


Lz = np.empty((40, 20000, r))                                 # long series for the autocorrelation time
Lz[:, 0] = rng.normal(size=(40, r))
for k in range(1, Lz.shape[1]):
    Lz[:, k] = phi * Lz[:, k - 1] + np.sqrt(1 - phi ** 2) * rng.normal(size=(40, r))
out["ar1"] = dict(level=float(A0.mean()), level_theory=NU, t50=t50((stat(Y) > q).mean(0)),
                  t50_theory=out["iid"]["t50_theory"], tau_int=tau_int(((Lz ** 2).sum(-1) > q).astype(float)),
                  tau_int_theory=tau_theory())

# ---------------------------------------------------------------- operating-point-dependent noise
X = conditions((R, len(tgrid)))
s_x = np.clip(1 + 0.5 * (X[..., 0] - mux[0]) / sdx[0], 0.2, None)
Y0 = X @ S.T + SIG * s_x[..., None] * rng.normal(size=(R, len(tgrid), m))
lev_th = float(np.mean(stats.chi2.sf(q / s_x.ravel() ** 2, r)))
Xs = X.copy(); Xs[..., 0] += 2 * sdx[0]                       # E2: shift towards noisier operation
s_s = np.clip(1 + 0.5 * (Xs[..., 0] - mux[0]) / sdx[0], 0.2, None)
Ys = Xs @ S.T + SIG * s_s[..., None] * rng.normal(size=(R, len(tgrid), m))
out["hetero"] = dict(level=float((stat(Y0) > q).mean()), level_theory=lev_th,
                     level_shift=float((stat(Ys) > q).mean()),
                     level_shift_theory=float(np.mean(stats.chi2.sf(q / s_s.ravel() ** 2, r))),
                     level_local_whitening=float((stat(Ys, s_s[..., None]) > q).mean()), level_local_theory=NU)

# ---------------------------------------------------------------- heavy tails: multivariate t, 4 dof
dof = 4
def tnoise(shape):
    g = rng.normal(size=shape + (m,)); w = rng.chisquare(dof, size=shape + (1,)) / dof
    return g / np.sqrt(w) * np.sqrt((dof - 2) / dof)
X = conditions((R, len(tgrid)))
Y0 = X @ S.T + SIG * tnoise((R, len(tgrid)))
Hold = conditions((20000,)) @ S.T + SIG * tnoise((20000,))
c_fit = float(np.quantile(stat(Hold), 1 - NU))
Y = Y0 + v * tgrid[None, :, None] * u
out["t4"] = dict(level_chi2=float((stat(Y0) > q).mean()), level_heldout=float((stat(Y0) > c_fit).mean()),
                 level_theory=NU, thr_over_chi2=c_fit / q, t50=t50((stat(Y) > c_fit).mean(0)),
                 t50_cert_heldout=float(np.sqrt(lam_star(c_fit)) * SIG / (v * kap)))

# ---------------------------------------------------------------- intermittent offset (present 30 % of the time)
p_on = 0.3
X = conditions((R, len(tgrid)))
Y0 = X @ S.T + SIG * rng.normal(size=(R, len(tgrid), m))
on = rng.random((R, len(tgrid))) < p_on
Y = Y0 + (on * v * tgrid)[..., None] * u
pred = p_on * F((v * tgrid * kap / SIG) ** 2) + (1 - p_on) * NU
late = tgrid >= 15
out["intermittent"] = dict(p_on=p_on, note="alpha = 0.5 exceeds the plateau p_on + (1 - p_on) nu: never reached",
                           alarm_late=float((stat(Y) > q).mean(0)[late].mean()), alarm_late_theory=float(pred[late].mean()))
a_int = 0.25
out["intermittent"]["t25"] = (lambda p: float(tgrid[np.flatnonzero(p >= a_int)[0]]))((stat(Y) > q).mean(0))
out["intermittent"]["t25_theory"] = float(tgrid[np.flatnonzero(pred >= a_int)[0]])

# ---------------------------------------------------------------- two sensors drifting together
u2 = np.zeros(m); u2[0], u2[1] = 1.0, 1.0
u2 /= np.linalg.norm(u2)
Y = Y0 + v * tgrid[None, :, None] * u2
out["pair"] = dict(kappa=float(np.linalg.norm(P @ u2)), kappa_single=float(kap), t50=t50((stat(Y) > q).mean(0)),
                   t50_theory=float(np.sqrt(lam_star()) * SIG / (v * np.linalg.norm(P @ u2))))

# ---------------------------------------------------------------- gain loss on sensor 0 (operating-point dependent)
gl = 0.05                                                    # fraction per unit time
g = 1 - gl * tgrid
Y = Y0.copy()
Y[..., 0] = Y0[..., 0] - (1 - g) * (X @ S[0])                # y_0 = g s_0'x + noise
Xm = conditions((20000,))
pred = np.array([np.mean(F(((1 - gg) * (Xm @ S[0]) * kap / SIG) ** 2)) for gg in g])
obs = (stat(Y) > q).mean(0)
cross = lambda c, a: float(tgrid[np.flatnonzero(c >= a)[0]])
out["gain"] = dict(t50=t50(obs), t50_theory=first_cross(pred), t30=cross(obs, 0.3), t30_theory=cross(pred, 0.3),
                   curve_rmse=float(np.sqrt(np.mean((obs - pred) ** 2))), ensemble_sd_at_half=float(np.sqrt(0.25 / R)),
                   note="alarm curve flat near 0.5: operating points near the sensor zero hide gain loss")

(HERE / "robust_synthetic.json").write_text(json.dumps(out, indent=1))
for k, d in out.items():
    print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in d.items()})
