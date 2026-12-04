"""Second case study: Tennessee Eastman process (fault-free runs of Rieth et al., 2017).

Data: Harvard Dataverse doi:10.7910/DVN/6C3JR1, files TEP_FaultFree_Training.RData and TEP_FaultFree_Testing.RData,
converted to .npz (arrays X[run, sample, 52 variables], 3-min sampling) with `--convert` (needs pyreadr).

Design
  * Variables: the 22 continuously measured process variables (xmeas_1..22).
  * Calibration: training runs 1-150 (fit) and 151-250 (thresholds), samples 21-500.
  * Test: testing runs 1-N, onset of degradation at sample 160 (8 h), horizon 40 h.
  * Degradation, one sensor at a time: offset ramp of v = 0.1 calibration sd per hour, and gain loss of 0.2 % per hour
    about the physical zero. Injected after simulation, i.e. drift of a monitoring transmitter that is not used for
    control (no feedback).
  * Common-mode: equal offset ramp (in sd units) on the three pressures xmeas_7, 13, 16 -- drift that resembles an
    operating change.
  * For each detector and scenario: ensemble alarm probability over test runs at every sample; t50 = first time it
    reaches 0.5.
  * Predictions (Corollary 2, Gaussian): ellipsoid t50 = sqrt(lambda*(22, nu, 0.5)) * r_j / v, where r_j = 1/sqrt(
    Lambda_jj) is the standardised residual sd of sensor j given all others (Lambda: fitted precision); per-variable
    limits (no redundancy) t50 = c / v. Ratio = redundancy speed-up.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
DATA = Path(sys.argv[sys.argv.index("--data") + 1]) if "--data" in sys.argv else HERE / "tep" / "data"
OUT = HERE / "tep"
FIG = HERE / "figures"
NU, SEED, ONSET, DT = 0.05, 0, 160, 0.05          # level, seed, onset sample, hours per sample
V_OFF, G_LOSS = 0.1, 0.002                         # sd per hour; fraction per hour
NTEST = int(sys.argv[sys.argv.index("--ntest") + 1]) if "--ntest" in sys.argv else 150
ORACLE = "--oracle" in sys.argv


def convert():
    import pyreadr
    for f, n in [("TEP_FaultFree_Training", 500), ("TEP_FaultFree_Testing", 960)]:
        v = list(pyreadr.read_r(str(DATA / f"{f}.RData")).values())[0]
        cols = [c for c in v.columns if c.startswith("xm")]
        np.savez_compressed(DATA / f"{f}.npz", X=v[cols].values.reshape(-1, n, len(cols)).astype(np.float32),
                            cols=np.array(cols))


if "--convert" in sys.argv:
    convert()
tr = np.load(DATA / "TEP_FaultFree_Training.npz")
te = np.load(DATA / "TEP_FaultFree_Testing.npz")
COLS = [str(c) for c in tr["cols"][:22]]
Xtr = tr["X"][:, 20:, :22].astype(np.float64)
Xte = te["X"][:NTEST, 20:, :22].astype(np.float64)       # sample index s -> row s-21
T0 = ONSET - 21                                          # row of onset in Xte
t_h = (np.arange(Xte.shape[1]) - T0) * DT                # hours since onset
Yfit = Xtr[:150].reshape(-1, 22)
Yhold = Xtr[150:250].reshape(-1, 22)
mu, sd = Yfit.mean(0), Yfit.std(0)
std = lambda Y: (Y - mu) / sd
rng = np.random.default_rng(SEED)
sub = std(Yfit[rng.choice(len(Yfit), 6000, replace=False)])


# ---------------------------------------------------------------- detectors (score: larger = more normal)
def build():
    from sklearn.covariance import MinCovDet
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.neural_network import MLPRegressor
    from sklearn.svm import OneClassSVM
    S = {}
    mcd = MinCovDet(random_state=SEED).fit(std(Yfit[rng.choice(len(Yfit), 20000, replace=False)]))
    S["Robust covariance"] = lambda Z: -mcd.mahalanobis(Z)
    S["Per-variable limits"] = lambda Z: -np.abs(Z).max(1)
    for name, mdl in {"Isolation forest": IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1),
                      "One-class SVM": OneClassSVM(kernel="rbf", gamma="scale", nu=NU),
                      "LOF": LocalOutlierFactor(n_neighbors=50, novelty=True, n_jobs=-1)}.items():
        mdl.fit(sub)
        S[name] = lambda Z, m=mdl: m.score_samples(Z)
    Zf = std(Yfit)
    ev, V = np.linalg.eigh(np.cov(Zf.T))
    k = int(np.searchsorted(np.cumsum(ev[::-1]) / ev.sum(), 0.90) + 1)   # 90 % variance
    P = np.eye(22) - V[:, ::-1][:, :k] @ V[:, ::-1][:, :k].T
    rsd = (Zf @ P).std(0)
    S["PCA-SPE"] = lambda Z: -np.einsum("ij,ij->i", Z @ P, Z @ P)
    S["max sensor residual"] = lambda Z: -np.abs((Z @ P) / rsd).max(1)
    ae = MLPRegressor(hidden_layer_sizes=(32, k, 32), activation="tanh", alpha=1e-4, max_iter=2000, tol=1e-6,
                      n_iter_no_change=50, random_state=SEED).fit(sub, sub)
    aw = 1.0 / (ae.predict(sub) - sub).std(0)
    S["Autoencoder"] = lambda Z: -((ae.predict(Z) - Z) ** 2).sum(1)
    S["Autoencoder, weighted"] = lambda Z: -(((ae.predict(Z) - Z) * aw) ** 2).sum(1)
    return S, mcd, k


S, mcd, K = build()
ref = std(Xte[:, :T0].reshape(-1, 22)) if ORACLE else std(Yhold)
THR = {n: np.quantile(f(ref), NU) for n, f in S.items()}
Lam = np.linalg.inv(mcd.covariance_)
r = 1 / np.sqrt(np.diag(Lam))                            # standardised residual sd given the other sensors


def alarm_prob(Xs):
    Z = std(Xs.reshape(-1, 22))
    return {n: (f(Z) < THR[n]).reshape(Xs.shape[:2]).mean(0) for n, f in S.items()}


def t50(p):
    i = np.flatnonzero((p >= 0.5) & (t_h >= 0))
    return float(t_h[i[0]]) if len(i) else None


ramp = np.clip(t_h, 0, None)
null = alarm_prob(Xte)
res = {"config": dict(nu=NU, ntest=NTEST, oracle=ORACLE, k=K, v_offset=V_OFF, gain_loss=G_LOSS),
       "cols": COLS, "r": r.tolist(), "mean_over_sd": (mu / sd).tolist(),
       "level": {n: float(p.mean()) for n, p in null.items()},
       "null_max": {n: float(p[t_h >= 0].max()) for n, p in null.items()},
       "offset": {}, "gain": {}, "common": {}}
for j in range(22):
    X = Xte.copy(); X[:, :, j] += V_OFF * sd[j] * ramp
    res["offset"][COLS[j]] = {n: t50(p) for n, p in alarm_prob(X).items()}
    X = Xte.copy(); X[:, :, j] *= 1 - G_LOSS * ramp
    res["gain"][COLS[j]] = {n: t50(p) for n, p in alarm_prob(X).items()}
    print(COLS[j], f"r={r[j]:.3f}", {n[:10]: res["offset"][COLS[j]][n] for n in S}, flush=True)
cm = [6, 12, 15]
X = Xte.copy(); X[:, :, cm] += V_OFF * sd[cm] * ramp[None, :, None]
pc = alarm_prob(X)
res["common"] = {n: t50(p) for n, p in pc.items()}
res["common_curves"] = {n: p[::4].tolist() for n, p in pc.items()}
dcm = np.zeros(22); dcm[cm] = 1
res["common_mahal_speed"] = float(np.sqrt(dcm @ Lam @ dcm))

# ---------------------------------------------------------------- predictions
lvl = res["level"]["Robust covariance"]
lam = optimize.brentq(lambda l: stats.ncx2.sf(stats.chi2.isf(lvl, 22), 22, l) - 0.5, 1e-6, 1e4)
c_pv = -THR["Per-variable limits"]
res["pred"] = {"ellipsoid": (np.sqrt(lam) * r / V_OFF).tolist(), "per_variable": [c_pv / V_OFF] * 22,
               "lambda_star": lam, "c_per_variable": float(c_pv)}
OUT.mkdir(exist_ok=True)
(OUT / f"tep{'_oracle' if ORACLE else ''}.json").write_text(json.dumps(res, indent=1))
print("levels", {n: round(v, 3) for n, v in res["level"].items()})
print("null max", {n: round(v, 3) for n, v in res["null_max"].items()})
print("common-mode", res["common"], "Mahalanobis speed per sd", res["common_mahal_speed"])
