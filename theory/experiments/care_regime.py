"""Why does the residual test lose its level on the turbines under an unseen season, and does a nonlinear or
regime-wise residual model fix it?

Time-ordered split as in care_study.py (fit on the first 50 % of the training year, threshold on the next 10 %, test on
the last 40 %). Residual models, all whitened by their reference residual covariance, threshold at the held-out
95 % quantile:
  linear     PCA (90 % variance) residual subspace (as certify.py)
  regime     separate linear residual model and threshold per power quintile (operating regime)
  nonlinear  each signal predicted from all others by gradient boosting (virtual sensors); residual vector whitened
Diagnosis: realised level inside / outside the calibration envelope of ambient temperature (sensor_0, between the 0.5
and 99.5 % quantiles of the fit period). Ambient temperature is not monitored; it only labels the test points.
Writes care/regime.json.
"""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.argv = sys.argv[:1] + [a for a in sys.argv[1:]]
import care_study as cs  # noqa: E402

NU = 0.05


def whiten(R):
    C = np.cov(R.T)
    e, U = np.linalg.eigh(C)
    keep = e > 1e-9 * e.max()
    return U[:, keep] / np.sqrt(e[keep])


def linear_model(Zfit, var=0.90):
    m = Zfit.shape[1]
    ev, V = np.linalg.eigh(np.cov(Zfit.T))
    k = int(np.searchsorted(np.cumsum(ev[::-1]) / ev.sum(), var) + 1)
    P = np.eye(m) - V[:, ::-1][:, :k] @ V[:, ::-1][:, :k].T
    W = whiten(Zfit @ P)
    W = P @ W
    return lambda Z: ((Z @ W) ** 2).sum(1)


def nonlinear_model(Zfit, rng, nmax=8000):
    from sklearn.ensemble import HistGradientBoostingRegressor
    idx = rng.choice(len(Zfit), min(nmax, len(Zfit)), replace=False)
    Zs = Zfit[idx]
    m = Zfit.shape[1]
    models = []
    for j in range(m):
        X = np.delete(Zs, j, axis=1)
        models.append(HistGradientBoostingRegressor(max_iter=100, learning_rate=0.15, max_leaf_nodes=31,
                                                    random_state=0).fit(X, Zs[:, j]))

    def resid(Z):
        return np.column_stack([Z[:, j] - models[j].predict(np.delete(Z, j, axis=1)) for j in range(m)])
    W = whiten(resid(Zs))
    return lambda Z: ((resid(Z) @ W) ** 2).sum(1)


def run(eid):
    cache = HERE / "care" / "regime" / f"{eid}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    cache.parent.mkdir(parents=True, exist_ok=True)
    res = _run(eid)
    cache.write_text(json.dumps(res))
    return res


def _run(eid):
    rng = np.random.default_rng(0)
    d, cols = cs.load(eid)
    d = d[d.status_type_id == 0]
    tr = d[d.train_test == "train"]
    n = len(tr)
    fit, hold, test = tr.iloc[: n // 2], tr.iloc[n // 2: int(n * 0.6)], tr.iloc[int(n * 0.6):]
    mu, sd = fit[cols].values.mean(0), fit[cols].values.std(0)
    sd[sd == 0] = 1
    std = lambda D: (D[cols].values - mu) / sd
    Zf, Zh, Zt = std(fit), std(hold), std(test)
    lo, hi = np.quantile(fit["sensor_0_avg"], [0.005, 0.995])
    inside = ((test["sensor_0_avg"] >= lo) & (test["sensor_0_avg"] <= hi)).values
    res = {"eid": int(eid), "frac_outside": float(1 - inside.mean()),
           "ambient_fit": [float(lo), float(hi)],
           "ambient_test": [float(test["sensor_0_avg"].min()), float(test["sensor_0_avg"].max())]}

    def levels(alarm):
        return dict(all=float(alarm.mean()), inside=float(alarm[inside].mean()),
                    outside=float(alarm[~inside].mean()) if (~inside).any() else None)

    T = linear_model(Zf)
    res["linear"] = levels(T(Zt) > np.quantile(T(Zh), 1 - NU))
    # regime-wise: power quintiles of the fit period
    p = fit["power_30_avg"].values
    edges = np.quantile(p, [0.2, 0.4, 0.6, 0.8])
    reg = lambda D: np.searchsorted(edges, D["power_30_avg"].values)
    rf, rh, rt = reg(fit), reg(hold), reg(test)
    alarm = np.zeros(len(Zt), bool)
    for g in range(5):
        Tg = linear_model(Zf[rf == g])
        alarm[rt == g] = Tg(Zt[rt == g]) > np.quantile(Tg(Zh[rh == g]), 1 - NU)
    res["regime"] = levels(alarm)
    T = nonlinear_model(Zf, rng)
    res["nonlinear"] = levels(T(Zt) > np.quantile(T(Zh), 1 - NU))
    print(eid, f"out={res['frac_outside']:.2f}",
          {k: (round(res[k]["all"], 3), round(res[k]["inside"], 3),
               None if res[k]["outside"] is None else round(res[k]["outside"], 3))
           for k in ("linear", "regime", "nonlinear")}, flush=True)
    return res


def drift(eid, v=0.05):
    """Interleaved-week split as care_study.py; offset ramp on each signal; t50 for linear and nonlinear residuals."""
    import pandas as pd
    cache = HERE / "care" / "regime" / f"drift_{eid}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    rng = np.random.default_rng(0)
    d, cols = cs.load(eid)
    d = d[d.status_type_id == 0]
    tr = d[d.train_test == "train"]
    wk = ((tr["t"] - tr["t"].iloc[0]).dt.days // 7).values % 6
    fit, hold, test = tr[wk < 3], tr[wk == 3], tr[wk >= 4]
    mu, sd = fit[cols].values.mean(0), fit[cols].values.std(0)
    sd[sd == 0] = 1
    std = lambda Y: (Y - mu) / sd
    Yt = test[cols].values
    cal = test["t"].dt.normalize()
    rank = {dd: i for i, dd in enumerate(sorted(cal.unique()))}
    dayi = cal.map(rank).values.astype(int)
    tau = dayi + ((test["t"] - cal).dt.total_seconds() / 86400).values
    nd = dayi.max() + 1
    cnt = np.bincount(dayi, minlength=nd)
    res = {"eid": int(eid)}
    for name, T in (("linear", linear_model(std(fit[cols].values))),
                    ("nonlinear", nonlinear_model(std(fit[cols].values), rng))):
        c = np.quantile(T(std(hold[cols].values)), 1 - NU)

        def t50(Y):
            a = (T(std(Y)) > c).astype(float)
            rate = np.where(cnt >= 24, np.bincount(dayi, a, minlength=nd) / np.maximum(cnt, 1), np.nan)
            sm = pd.Series(rate).rolling(7, center=True, min_periods=4).median().values
            i = np.flatnonzero(sm >= 0.5)
            return float(i[0]) if len(i) else None
        res[name] = {"level": float((T(std(Yt)) > c).mean()), "t50": []}
        for j in range(len(cols)):
            Y = Yt.copy()
            Y[:, j] += v * sd[j] * tau
            res[name]["t50"].append(t50(Y))
    res["test_days"] = int(nd)
    cache.write_text(json.dumps(res))
    print(eid, "drift done", flush=True)
    return res


if __name__ == "__main__":
    if "--drift" in sys.argv:
        ids = sorted(int(e) for e in cs.NORMAL)
        with ProcessPoolExecutor(4) as ex:
            out = list(ex.map(drift, ids))
        (HERE / "care" / "regime_drift.json").write_text(json.dumps(out, indent=1))
        H = 999
        for k in ("linear", "nonlinear"):
            t = np.array([H if x is None else x for o in out for x in o[k]["t50"]])
            print(k, "level", round(float(np.mean([o[k]["level"] for o in out])), 3), "median t50", np.median(t),
                  "detected", round(float((t < H).mean()), 3))
        a = np.array([H if x is None else x for o in out for x in o["linear"]["t50"]])
        b = np.array([H if x is None else x for o in out for x in o["nonlinear"]["t50"]])
        m = (a < H) & (b < H)
        print("nonlinear/linear t50 ratio median", np.median(b[m] / np.maximum(a[m], 0.5)),
              np.quantile(b[m] / np.maximum(a[m], 0.5), [.1, .9]))
        sys.exit()
    ids = sorted(int(e) for e in cs.ev.event_id)
    if "--one" in sys.argv:
        ids = ids[:1]
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(run, ids))
    summ = {}
    for k in ("linear", "regime", "nonlinear"):
        a = np.array([o[k]["all"] for o in out])
        i = np.array([o[k]["inside"] for o in out])
        o_ = np.array([o[k]["outside"] for o in out if o[k]["outside"] is not None])
        summ[k] = dict(all_median=float(np.median(a)), all_range=[float(a.min()), float(a.max())],
                       inside_median=float(np.median(i)), inside_range=[float(i.min()), float(i.max())],
                       outside_median=float(np.median(o_)) if len(o_) else None)
    summ["frac_outside_median"] = float(np.median([o["frac_outside"] for o in out]))
    (HERE / "care" / "regime.json").write_text(json.dumps({"datasets": out, "summary": summ}, indent=1))
    print(json.dumps(summ, indent=1))
