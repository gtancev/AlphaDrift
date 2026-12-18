"""Third case study: wind-turbine SCADA data, CARE to Compare, Wind Farm A (Guck et al., 2024).

Data: Zenodo doi:10.5281/zenodo.10958774 (CARE_To_Compare.zip -> "Wind Farm A.zip"), extracted to care/data/.
Wind Farm A: 5 onshore turbines (EDP open data), 22 datasets of about one year of 10-min averages each, 11 ending in a
labelled anomaly event (component failure) and 11 normal.

Design
  * Monitored vector: all 10-min averages except angles (wind and nacelle direction) and grid frequency; only rows
    with status 0 (normal production). Redundancy is physical: three-phase currents, voltages, stator, inverter and
    transformer temperatures; generator vs. rotor speed; measured vs. estimated wind speed.
  * Nuisance alarms: training part in time order, fit on the first 50 %, thresholds on the next 10 %, realised level on
    the last 40 % (about five months, including a seasonal change the reference has not seen).
  * Injected drift (normal datasets): interleaved weeks (fit 3, hold 1, test 2 of every 6), so that the reference
    covers the seasons; offset ramp of V calibration sd per elapsed test day on one monitored signal at a time.
    t50 = first test day on which the centred 7-day rolling median of the daily alarm rate reaches 0.5.
  * Prediction (Corollary 2): ellipsoid t50 = sqrt(lambda*(m, level, 0.5)) * r_j / V with r_j = 1/sqrt(Lambda_jj).
  * Real anomaly events (all 22 datasets): alarm rate in the event window, anomaly vs. normal events.
  Options: --oracle (thresholds at nu on the undegraded test part), --workers N.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
DATA = HERE / "care" / "data"
NU, SEED, V = 0.05, 0, 0.05
ORACLE = "--oracle" in sys.argv
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
DROP = {"sensor_1_avg", "sensor_2_avg", "sensor_42_avg", "sensor_26_avg"}


def load(eid):
    d = pd.read_csv(DATA / "datasets" / f"{eid}.csv", sep=";")
    cols = [c for c in d.columns if c.endswith("_avg") and c not in DROP]
    d["t"] = pd.to_datetime(d["time_stamp"])
    return d.dropna(subset=cols), cols


def build(Zfit, rng):
    from sklearn.covariance import MinCovDet
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.neural_network import MLPRegressor
    from sklearn.svm import OneClassSVM
    m = Zfit.shape[1]
    sub = Zfit[rng.choice(len(Zfit), min(6000, len(Zfit)), replace=False)]
    S = {}
    mcd = MinCovDet(random_state=SEED, support_fraction=0.9).fit(Zfit[rng.choice(len(Zfit), min(15000, len(Zfit)),
                                                                                 replace=False)])
    S["Robust covariance"] = lambda Z: -mcd.mahalanobis(Z)
    S["Per-variable limits"] = lambda Z: -np.abs(Z).max(1)
    for name, mdl in {"Isolation forest": IsolationForest(n_estimators=200, random_state=SEED, n_jobs=1),
                      "One-class SVM": OneClassSVM(kernel="rbf", gamma="scale", nu=NU),
                      "LOF": LocalOutlierFactor(n_neighbors=50, novelty=True, n_jobs=1)}.items():
        mdl.fit(sub)
        S[name] = lambda Z, mm=mdl: mm.score_samples(Z)
    ev, Vv = np.linalg.eigh(np.cov(Zfit.T))
    k = int(np.searchsorted(np.cumsum(ev[::-1]) / ev.sum(), 0.90) + 1)
    P = np.eye(m) - Vv[:, ::-1][:, :k] @ Vv[:, ::-1][:, :k].T
    rsd = (Zfit @ P).std(0)
    S["PCA-SPE"] = lambda Z: -np.einsum("ij,ij->i", Z @ P, Z @ P)
    S["max sensor residual"] = lambda Z: -np.abs((Z @ P) / rsd).max(1)
    ae = MLPRegressor(hidden_layer_sizes=(64, k, 64), activation="tanh", alpha=1e-4, max_iter=1000, tol=1e-6,
                      n_iter_no_change=30, random_state=SEED).fit(sub, sub)
    aw = 1.0 / (ae.predict(sub) - sub).std(0)
    S["Autoencoder"] = lambda Z: -((ae.predict(Z) - Z) ** 2).sum(1)
    S["Autoencoder, weighted"] = lambda Z: -(((ae.predict(Z) - Z) * aw) ** 2).sum(1)
    r = 1 / np.sqrt(np.diag(np.linalg.inv(mcd.covariance_)))
    return S, r, k


def thresholds(S, Zref):
    return {nm: np.quantile(f(Zref), NU) for nm, f in S.items()}


def run(eid):
    cache = HERE / "care" / ("per_oracle" if ORACLE else "per") / f"{eid}.json"
    if cache.exists() and "--rerun" not in sys.argv:
        return json.loads(cache.read_text())
    cache.parent.mkdir(parents=True, exist_ok=True)
    res = _run(eid)
    cache.write_text(json.dumps(res))
    return res


def _run(eid):
    rng = np.random.default_rng(SEED)
    d, cols = load(eid)
    d = d[d.status_type_id == 0]
    tr, pr = d[d.train_test == "train"], d[d.train_test == "prediction"]
    res = {"eid": eid, "cols": cols}

    # (1) time-ordered split: nuisance alarms when the reference misses part of the envelope (season)
    n = len(tr)
    fit, hold, test = tr.iloc[: n // 2], tr.iloc[n // 2: int(n * 0.6)], tr.iloc[int(n * 0.6):]
    mu, sd = fit[cols].values.mean(0), fit[cols].values.std(0)
    sd[sd == 0] = 1
    S, _, _ = build((fit[cols].values - mu) / sd, rng)
    thr = thresholds(S, (hold[cols].values - mu) / sd)
    Zt = (test[cols].values - mu) / sd
    res["ordered_level"] = {nm: float((f(Zt) < thr[nm]).mean()) for nm, f in S.items()}

    # (2) interleaved weeks: fit 3, hold 1, test 2 of every 6 weeks
    wk = ((tr["t"] - tr["t"].iloc[0]).dt.days // 7).values % 6
    fit, hold, test = tr[wk < 3], tr[wk == 3], tr[wk >= 4]
    mu, sd = fit[cols].values.mean(0), fit[cols].values.std(0)
    sd[sd == 0] = 1
    std = lambda Y: (Y - mu) / sd
    S, r, k = build(std(fit[cols].values), rng)
    Yt = test[cols].values
    thr = thresholds(S, std(Yt) if ORACLE else std(hold[cols].values))
    cal = test["t"].dt.normalize()
    rank = {dd: i for i, dd in enumerate(sorted(cal.unique()))}
    dayi = cal.map(rank).values.astype(int)
    tau = dayi + ((test["t"] - cal).dt.total_seconds() / 86400).values    # elapsed test days
    nd = dayi.max() + 1
    cnt = np.bincount(dayi, minlength=nd)

    def daily(Y):
        Z = std(Y)
        return {nm: np.where(cnt >= 24, np.bincount(dayi, (f(Z) < thr[nm]).astype(float), minlength=nd)
                             / np.maximum(cnt, 1), np.nan) for nm, f in S.items()}

    def smooth(rate):          # centred 7-day rolling median: robust to single days of unusual operation
        return pd.Series(rate).rolling(7, center=True, min_periods=4).median().values

    def t50(rate):
        i = np.flatnonzero(smooth(rate) >= 0.5)
        return float(i[0]) if len(i) else None

    res.update(r=r.tolist(), k=k, n_fit=len(fit), n_test=len(test), test_days=int(nd))
    null = daily(Yt)
    res["level"] = {nm: float(np.nanmean(v)) for nm, v in null.items()}
    res["null_max_day"] = {nm: float(np.nanmax(v)) for nm, v in null.items()}
    res["null_max_smoothed"] = {nm: float(np.nanmax(smooth(v))) for nm, v in null.items()}
    if len(pr):
        Zp = std(pr[cols].values)
        thr_h = thresholds(S, std(hold[cols].values))
        res["event_rate"] = {nm: float((f(Zp) < thr_h[nm]).mean()) for nm, f in S.items()}
    if eid in NORMAL:
        res["offset"] = {}
        for j, c in enumerate(cols):
            Y = Yt.copy()
            Y[:, j] += V * sd[j] * tau
            res["offset"][c] = {nm: t50(v) for nm, v in daily(Y).items()}
        lvl = res["level"]["Robust covariance"]
        m = len(cols)
        lam = optimize.brentq(lambda l: stats.ncx2.sf(stats.chi2.isf(lvl, m), m, l) - 0.5, 1e-6, 1e5)
        res["lambda_star"] = lam
        res["pred_ellipsoid"] = (np.sqrt(lam) * r / V).tolist()
        res["c_per_variable"] = float(-thr["Per-variable limits"])
        c = float(-thr["Robust covariance"])               # actual threshold of the fitted ellipsoid (squared distance)
        lam_c = optimize.brentq(lambda l: stats.ncx2.sf(c, m, l) - 0.5, 1e-6, 1e6)
        res["thr_robust_cov"], res["chi2_quantile"] = c, float(stats.chi2.isf(lvl, m))
        res["pred_ellipsoid_thr"] = (np.sqrt(lam_c) * r / V).tolist()
    print(eid, "levels", {nm[:8]: round(v, 3) for nm, v in res["level"].items()}, flush=True)
    return res


ev = pd.read_csv(DATA / "event_info.csv", sep=";")
NORMAL = set(ev.loc[ev.event_label == "normal", "event_id"])
if __name__ == "__main__":
    ids = ev["event_id"].tolist()
    with ProcessPoolExecutor(WORKERS) as ex:
        out = list(ex.map(run, ids))
    labels = dict(zip(ev.event_id, ev.event_label))
    res = {"config": dict(nu=NU, v=V, oracle=ORACLE), "labels": {int(k): v for k, v in labels.items()},
           "datasets": {int(o["eid"]): o for o in out}}
    (HERE / "care").mkdir(exist_ok=True)
    (HERE / "care" / f"care{'_oracle' if ORACLE else ''}.json").write_text(json.dumps(res, indent=1))
