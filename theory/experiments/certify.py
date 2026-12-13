"""Certificate check (Theorem "Reliability"): certified vs observed detection times of the residual test.

The residual test is the whitened residual statistic T(z) = ||W' z||^2 with W spanning the residual subspace of a
PCA model (90 % variance) fitted on the reference period and whitened by the reference residual covariance (rank r).
Certificate for an offset ramp of v reference sd per unit time on sensor j (Theorem, part ii):
    t_j = sqrt(lambda*) / (v kappa_j),  kappa_j = ||W' e_j||,
with lambda* from the chi^2_r threshold ("chi2") or from the threshold fitted on held-out reference data ("fitted").
Studies and protocols are those of tep_study.py and care_study.py (same splits, same t50 definitions).
Writes certify.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
NU = 0.05


def residual_test(Zfit, var=0.90):
    m = Zfit.shape[1]
    ev, V = np.linalg.eigh(np.cov(Zfit.T))
    k = int(np.searchsorted(np.cumsum(ev[::-1]) / ev.sum(), var) + 1)
    P = np.eye(m) - V[:, ::-1][:, :k] @ V[:, ::-1][:, :k].T
    e, U = np.linalg.eigh(np.cov((Zfit @ P).T))
    r = m - k
    W = U[:, -r:] / np.sqrt(e[-r:])                       # whitening on the residual subspace
    return (lambda Z: ((Z @ W) ** 2).sum(1)), np.linalg.norm(W, axis=1), r, k


def lam_star(c, r, a=0.5):
    return optimize.brentq(lambda l: stats.ncx2.sf(c, r, l) - a, 1e-9, 1e7)


def certificate(T, kappa, r, ref, v):
    c_chi2, c_fit = stats.chi2.isf(NU, r), np.quantile(T(ref), 1 - NU)
    return c_chi2, c_fit, np.sqrt(lam_star(c_chi2, r)) / (v * kappa), np.sqrt(lam_star(c_fit, r)) / (v * kappa)


# ------------------------------------------------------------------ Tennessee Eastman
def tep(ntest=150, v=0.1, onset=160, dt=0.05):
    D = HERE / "tep" / "data"
    Xtr = np.load(D / "TEP_FaultFree_Training.npz")["X"][:, 20:, :22].astype(float)
    Xte = np.load(D / "TEP_FaultFree_Testing.npz")["X"][:ntest, 20:, :22].astype(float)
    T0 = onset - 21
    t_h = (np.arange(Xte.shape[1]) - T0) * dt
    Yfit, Yhold = Xtr[:150].reshape(-1, 22), Xtr[150:250].reshape(-1, 22)
    mu, sd = Yfit.mean(0), Yfit.std(0)
    std = lambda Y: (Y - mu) / sd
    T, kappa, r, k = residual_test(std(Yfit))
    c_chi2, c_fit, cert_chi2, cert_fit = certificate(T, kappa, r, std(Yhold), v)
    ramp = np.clip(t_h, 0, None)

    def t50(X, c):
        p = (T(std(X.reshape(-1, 22))) > c).reshape(X.shape[:2]).mean(0)
        i = np.flatnonzero((p >= 0.5) & (t_h >= 0))
        return float(t_h[i[0]]) if len(i) else None

    obs = {"chi2": [], "fitted": []}
    for j in range(22):
        X = Xte.copy()
        X[:, :, j] += v * sd[j] * ramp
        obs["chi2"].append(t50(X, c_chi2))
        obs["fitted"].append(t50(X, c_fit))
    Tn = T(std(Xte.reshape(-1, 22)))
    return dict(r=r, k=k, kappa=kappa.tolist(), thr_chi2=float(c_chi2), thr_fitted=float(c_fit),
                level_chi2=float((Tn > c_chi2).mean()), level_fitted=float((Tn > c_fit).mean()),
                cert_chi2=cert_chi2.tolist(), cert_fitted=cert_fit.tolist(), obs=obs, unit="h")


# ------------------------------------------------------------------ CARE wind farm A
def care(v=0.05):
    sys.argv = [sys.argv[0]]
    import care_study as cs
    out = {}
    for eid in sorted(cs.ev.event_id):
        d, cols = cs.load(eid)
        d = d[d.status_type_id == 0]
        tr = d[d.train_test == "train"]
        res = {}
        # time-ordered split: level when the reference misses part of the envelope (season)
        n = len(tr)
        fit, hold, test = tr.iloc[: n // 2], tr.iloc[n // 2: int(n * 0.6)], tr.iloc[int(n * 0.6):]
        mu, sd = fit[cols].values.mean(0), fit[cols].values.std(0)
        sd[sd == 0] = 1
        T, kappa, r, k = residual_test((fit[cols].values - mu) / sd)
        c = np.quantile(T((hold[cols].values - mu) / sd), 1 - NU)
        res["ordered_level"] = float((T((test[cols].values - mu) / sd) > c).mean())
        # interleaved weeks
        wk = ((tr["t"] - tr["t"].iloc[0]).dt.days // 7).values % 6
        fit, hold, test = tr[wk < 3], tr[wk == 3], tr[wk >= 4]
        mu, sd = fit[cols].values.mean(0), fit[cols].values.std(0)
        sd[sd == 0] = 1
        std = lambda Y: (Y - mu) / sd
        T, kappa, r, k = residual_test(std(fit[cols].values))
        c_chi2, c_fit, cert_chi2, cert_fit = certificate(T, kappa, r, std(hold[cols].values), v)
        Yt = test[cols].values
        cal = test["t"].dt.normalize()
        rank = {dd: i for i, dd in enumerate(sorted(cal.unique()))}
        dayi = cal.map(rank).values.astype(int)
        tau = dayi + ((test["t"] - cal).dt.total_seconds() / 86400).values
        nd = dayi.max() + 1
        cnt = np.bincount(dayi, minlength=nd)

        def t50(Y):
            a = (T(std(Y)) > c_fit).astype(float)
            rate = np.where(cnt >= 24, np.bincount(dayi, a, minlength=nd) / np.maximum(cnt, 1), np.nan)
            sm = pd.Series(rate).rolling(7, center=True, min_periods=4).median().values
            i = np.flatnonzero(sm >= 0.5)
            return float(i[0]) if len(i) else None

        res.update(r=r, k=k, test_days=int(nd), thr_chi2=float(c_chi2), thr_fitted=float(c_fit),
                   level_fitted=float((T(std(Yt)) > c_fit).mean()),
                   level_chi2=float((T(std(Yt)) > c_chi2).mean()), kappa=kappa.tolist())
        if eid in cs.NORMAL:
            obs = []
            for j in range(len(cols)):
                Y = Yt.copy()
                Y[:, j] += v * sd[j] * tau
                obs.append(t50(Y))
            res.update(cert_chi2=cert_chi2.tolist(), cert_fitted=cert_fit.tolist(), obs=obs)
        out[int(eid)] = res
        print(eid, f"r={r} level={res['level_fitted']:.3f} ordered={res['ordered_level']:.3f}", flush=True)
    return dict(datasets=out, normal=sorted(int(e) for e in cs.NORMAL), unit="test days")


# ------------------------------------------------------------------ calibration size (Tennessee Eastman)
def tep_ncal(sizes=(200, 500, 2000, 10000), reps=5, ntest=150, v=0.1, onset=160, dt=0.05):
    """Certified vs observed time and realised level when the residual model is fitted on N calibration samples."""
    D = HERE / "tep" / "data"
    Xtr = np.load(D / "TEP_FaultFree_Training.npz")["X"][:, 20:, :22].astype(float)
    Xte = np.load(D / "TEP_FaultFree_Testing.npz")["X"][:ntest, 20:, :22].astype(float)
    T0 = onset - 21
    t_h = (np.arange(Xte.shape[1]) - T0) * dt
    ramp = np.clip(t_h, 0, None)
    Yfit_all, Yhold_all = Xtr[:150].reshape(-1, 22), Xtr[150:250].reshape(-1, 22)
    rng = np.random.default_rng(1)
    out = []
    for N in sizes:
        for rep in range(reps):
            Yfit = Yfit_all[rng.choice(len(Yfit_all), N, replace=False)]
            Yhold = Yhold_all[rng.choice(len(Yhold_all), N, replace=False)]
            mu, sd = Yfit.mean(0), Yfit.std(0)
            std = lambda Y: (Y - mu) / sd
            T, kappa, r, k = residual_test(std(Yfit))
            _, c, _, cert = certificate(T, kappa, r, std(Yhold), v)
            Tn = T(std(Xte.reshape(-1, 22)))
            ratios = []
            for j in np.flatnonzero(cert < 40):
                X = Xte.copy()
                X[:, :, j] += v * sd[j] * ramp
                p_ = (T(std(X.reshape(-1, 22))) > c).reshape(X.shape[:2]).mean(0)
                i = np.flatnonzero((p_ >= 0.5) & (t_h >= 0))
                ratios.append(float(t_h[i[0]]) / cert[j] if len(i) else np.inf)
            out.append(dict(N=N, rep=rep, k=k, level=float((Tn > c).mean()), n_cert=len(ratios),
                            ratio_median=float(np.median(ratios)), ratio_max=float(np.max(ratios)),
                            ratio_min=float(np.min(ratios)), cert=cert.tolist()))
            print(out[-1]["N"], rep, k, round(out[-1]["level"], 3), len(ratios), round(out[-1]["ratio_median"], 2),
                  round(out[-1]["ratio_min"], 2), round(out[-1]["ratio_max"], 2), flush=True)
    return out


def summary(R):
    def ratio(cert, obs, horizon):
        cert, obs = np.asarray(cert, float), np.array([np.nan if o is None else o for o in obs])
        m = (cert < horizon) & (cert > 1e-9)
        q = obs[m] / cert[m]
        return dict(n=int(m.sum()), detected=int(np.isfinite(q).sum()), median=float(np.nanmedian(q)),
                    q10=float(np.nanquantile(q, .1)), q90=float(np.nanquantile(q, .9)),
                    frac_within=float(np.nanmean(np.where(np.isfinite(q), q, np.inf) <= 1.1)))
    nc = R.get("tep_ncal", [])
    t = R["tep"]
    s = {"tep_ncal": {N: dict(level_mean=float(np.mean([x["level"] for x in nc if x["N"] == N])),
                              level_range=[float(min(x["level"] for x in nc if x["N"] == N)),
                                           float(max(x["level"] for x in nc if x["N"] == N))],
                              ratio_median=float(np.median([x["ratio_median"] for x in nc if x["N"] == N])),
                              ratio_range=[float(min(x["ratio_min"] for x in nc if x["N"] == N)),
                                           float(max(x["ratio_max"] for x in nc if x["N"] == N))])
                      for N in sorted({x["N"] for x in nc})},
         "tep": dict(level_chi2=t["level_chi2"], level_fitted=t["level_fitted"], r=t["r"],
                     chi2=ratio(t["cert_chi2"], t["obs"]["chi2"], 40),
                     fitted=ratio(t["cert_fitted"], t["obs"]["fitted"], 40))}
    C = {int(k): v for k, v in R["care"]["datasets"].items()}
    N = R["care"]["normal"]
    cert = np.concatenate([C[e]["cert_fitted"] for e in N])
    obs = sum([C[e]["obs"] for e in N], [])
    hor = min(C[e]["test_days"] for e in N)
    s["care"] = dict(level_fitted=float(np.mean([C[e]["level_fitted"] for e in C])),
                     level_chi2=float(np.mean([C[e]["level_chi2"] for e in C])),
                     ordered_level=float(np.median([C[e]["ordered_level"] for e in C])),
                     thr_over_chi2=float(np.median([C[e]["thr_fitted"] / C[e]["thr_chi2"] for e in C])),
                     r_range=[int(min(C[e]["r"] for e in C)), int(max(C[e]["r"] for e in C))],
                     fitted=ratio(cert, obs, hor))
    return s


if __name__ == "__main__":
    f = HERE / "certify.json"
    R = json.loads(f.read_text()) if f.exists() else {}
    if "tep" in sys.argv[1:] or "tep" not in R:
        R["tep"] = tep()
    if "care" in sys.argv[1:] or "care" not in R:
        R["care"] = care()
    if "ncal" in sys.argv[1:] or "tep_ncal" not in R:
        R["tep_ncal"] = tep_ncal()
        f.write_text(json.dumps(R, indent=1))
    R["summary"] = summary(R)
    f.write_text(json.dumps(R, indent=1))
    print(json.dumps(R["summary"], indent=1))
