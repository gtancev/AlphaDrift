"""Real-data case study: a co-located network of low-cost electrochemical sensor devices.

Data: Zimmerman et al. (2018), raw signals of CO, NO2 and oxidising-gas sensors of six co-located devices
(m = 18 channels, n = 3 gases), 30 Oct 2016 - 8 Jan 2017, with reference monitors.

Parts
  A  Nuisance alarms on unmodified data: single-device vs network detectors around a real
     distribution shift (the November CO episode).
  B  Injected degradation (offset drift on one channel, uniform gain loss of one device), each of the six
     devices in turn as target: detection delay, and the initial dip under gain loss.
  C  Real drift relative to the network: bi-weekly gain and offset of every sensor against the consensus
     of the other devices.

Usage: python case_study.py [--quick] [--cal-days 21] [--nu 0.05] [--crit-mult 5] [--seed 0] [--tag NAME]
With --tag, only the numbers are written (robustness/case_study_NAME.json); no figures.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_experiments import Learned, SPE, C, TEXT, save  # noqa: E402  (shared detectors and style)

QUICK = "--quick" in sys.argv


def _arg(name, default, cast):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


TAG = _arg("--tag", None, str)
SEED = _arg("--seed", 0, int)
ORACLE = "--oracle" in sys.argv   # thresholds at level nu on the undegraded test data (matched realised level)
OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / "Zimmerman" / "Zimmerman2018.csv"
GAS = ["CO-B41", "NO2-B43F", "OX-B431"]
GLAB = {"CO-B41": "CO", "NO2-B43F": "NO$_2$", "OX-B431": "OX"}
DEV = [1, 4, 7, 8, 16, 17]
START, END = "2016-10-30", "2017-01-08"
CAL_DAYS = _arg("--cal-days", 21, int)
NU = _arg("--nu", 0.05, float)

d = pd.read_csv(DATA, index_col=0, parse_dates=True)
cols = [f"Alphasense_{g}#{k}" for k in DEV for g in GAS]
win = d.loc[START:END]
X = win[cols].dropna()
REF = win.loc[X.index, ["CO_ref", "NO2_ref", "O3_ref"]]
t0 = X.index[0]
is_cal = X.index < t0 + pd.Timedelta(days=CAL_DAYS)
Xc, Xt = X[is_cal], X[~is_cal]
test_start = Xt.index[0]
day = ((Xt.index - test_start) / pd.Timedelta(days=1)).values      # days since test start
dkey = np.floor(day).astype(int)
results = dict(rows=len(X), cal_rows=int(is_cal.sum()), test_rows=len(Xt),
               test_days=int(dkey.max()) + 1, devices=DEV)


def dev_cols(k):
    return [f"Alphasense_{g}#{k}" for g in GAS]


class Scored:
    """Detector with a score (higher = more normal) and a threshold set on held-out calibration data,
    so that every detector runs at the same nominal level nu."""
    def __init__(self, score_fn, Yhold):
        self.score = score_fn
        self.thr = np.quantile(score_fn(Yhold), NU)

    def alarm(self, Y):
        return self.score(Y) < self.thr


def build(scope_cols):
    """Fit on the first part of the calibration period, set thresholds on the rest."""
    Yc = Xc[scope_cols].values
    nfit = int(len(Yc) * 2 / 3)
    Yf, Yh = Yc[:nfit], Yc[nfit:]
    if ORACLE:
        Yh = Xt[scope_cols].values
    mu, sd = Yf.mean(0), Yf.std(0)
    std = lambda Y: (Y - mu) / sd
    from sklearn.covariance import EllipticEnvelope
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.svm import OneClassSVM
    models = {"Robust covariance": EllipticEnvelope(random_state=SEED),
              "Isolation forest": IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1),
              "One-class SVM": OneClassSVM(kernel="rbf", gamma="scale", nu=NU),
              "LOF": LocalOutlierFactor(n_neighbors=50, novelty=True, n_jobs=-1)}
    dets = {}
    for n, mdl in models.items():
        mdl.fit(std(Yf))
        dets[n] = Scored(lambda Y, mdl=mdl: mdl.score_samples(std(Y)), Yh)
    if len(scope_cols) > 3:
        _, _, Vt = np.linalg.svd(std(Yf) - std(Yf).mean(0), full_matrices=False)
        P = np.eye(len(scope_cols)) - Vt[:3].T @ Vt[:3]
        res = lambda Y: (std(Y) - std(Yf).mean(0)) @ P
        rsd = res(Yf).std(0)
        dets["PCA-SPE"] = Scored(lambda Y: -np.einsum("ij,ij->i", res(Y), res(Y)), Yh)
        dets["max sensor residual"] = Scored(lambda Y: -np.abs(res(Y) / rsd).max(1), Yh)
        from sklearn.neural_network import MLPRegressor
        ae = MLPRegressor(hidden_layer_sizes=(32, 3, 32), activation="tanh", alpha=1e-4, max_iter=3000,
                          tol=1e-6, n_iter_no_change=50, random_state=SEED).fit(std(Yf), std(Yf))
        dets["Autoencoder"] = Scored(lambda Y: -((ae.predict(std(Y)) - std(Y)) ** 2).sum(1), Yh)
        aw = 1.0 / (ae.predict(std(Yf)) - std(Yf)).std(0)   # residual-weighted reconstruction error
        dets["Autoencoder, weighted"] = Scored(lambda Y: -(((ae.predict(std(Y)) - std(Y)) * aw) ** 2).sum(1), Yh)
    return dets


def daily(alarms):
    s = pd.Series(alarms.astype(float)).groupby(dkey).agg(["mean", "size"])
    s = s[s["size"] >= 24]
    return s["mean"]


# ------------------------------------------------------------------ A: nuisance alarms (no injection)
net = build(cols)
A = {"network": {k: daily(v.alarm(Xt[cols].values)).tolist() for k, v in net.items()}}
single = {}
for k in DEV:
    dets = build(dev_cols(k))
    single[k] = dets
    A[f"device {k}"] = {n: daily(v.alarm(Xt[dev_cols(k)].values)).tolist() for n, v in dets.items()}
days_idx = daily(np.zeros(len(Xt), bool)).index.values
co_daily = REF["CO_ref"][~is_cal].groupby(dkey).mean().reindex(days_idx)
results["A"] = dict(days=days_idx.tolist(), co_ref=co_daily.tolist(), daily=A)


def summarise(series_list):
    a = np.array(series_list)
    return dict(mean_rate=float(np.mean(a)), alarm_days=float(np.mean(a >= 0.5)))


sumA = {"network": {n: summarise(v) for n, v in A["network"].items()}}
for n in ["Robust covariance", "Isolation forest", "One-class SVM", "LOF"]:
    vals = [summarise(A[f"device {k}"][n]) for k in DEV]
    sumA.setdefault("single device (median over devices)", {})[n] = {
        "mean_rate": float(np.median([v["mean_rate"] for v in vals])),
        "alarm_days": float(np.median([v["alarm_days"] for v in vals]))}
results["A_summary"] = sumA

# ------------------------------------------------------------------ B: injected degradation
# Clean-condition signal z per channel: intercept of a regression on the reference concentrations.
cal_ref = REF[is_cal].dropna()
Z = {}
for c in cols:
    Aref = np.column_stack([np.ones(len(cal_ref)), cal_ref.values])
    coef, *_ = np.linalg.lstsq(Aref, Xc.loc[cal_ref.index, c].values, rcond=None)
    Z[c] = coef[0]
SD = Xc.std()
OFF_RATE = 0.25        # offset drift per week, in calibration standard deviations of the channel
GAIN_RATE = 0.05       # uniform gain loss per week


def inject(k, kind):
    Y = Xt.copy()
    tw = day / 7.0
    if kind == "offset CO":
        c = f"Alphasense_CO-B41#{k}"; Y[c] = Y[c] + OFF_RATE * SD[c] * tw
    elif kind == "offset NO2":
        c = f"Alphasense_NO2-B43F#{k}"; Y[c] = Y[c] + OFF_RATE * SD[c] * tw
    elif kind == "gain loss":
        g = np.clip(1 - GAIN_RATE * tw, 0, None)
        for c in dev_cols(k):
            Y[c] = Z[c] + g * (Y[c] - Z[c])
    return Y


def delay(series, base):
    s = pd.Series(series, index=days_idx)
    b = pd.Series(base, index=days_idx)
    hit = s[(s >= 0.5) & (b < 0.5)]
    return float(hit.index[0]) if len(hit) else np.inf


kinds = ["offset CO", "offset NO2", "gain loss"]
CRIT = _arg("--crit-mult", 5.0, float) * NU   # detection: first day with alarm rate >= 5 nu (baseline below)
CURVES = {kd: {} for kd in kinds}      # daily alarm-rate curves per scenario, detector and target device
BASE = {}
for kd in kinds:
    for k in (DEV if not QUICK else DEV[:2]):
        Y = inject(k, kd)
        for n, v in net.items():
            CURVES[kd].setdefault("Network: " + n, []).append(daily(v.alarm(Y[cols].values)).tolist())
            BASE["Network: " + n] = [A["network"][n]] * len(DEV)
        for n, v in single[k].items():
            CURVES[kd].setdefault("Single device: " + n, []).append(daily(v.alarm(Y[dev_cols(k)].values)).tolist())
            BASE.setdefault("Single device: " + n, {})[k] = A[f"device {k}"][n]


def base_for(name, i):
    b = BASE[name]
    return b[i] if isinstance(b, list) else b[DEV[i]]


def delay(series, base, crit=CRIT):
    s, b = np.asarray(series), np.asarray(base)
    hit = np.where((s >= crit) & (b < crit))[0]
    return float(days_idx[hit[0]]) if len(hit) else np.inf


def window_rate(series, lo, hi):
    s = pd.Series(series, index=days_idx)
    return float(s[(s.index >= lo) & (s.index < hi)].mean())


B, POWER = {}, {}
for kd in kinds:
    B[kd], POWER[kd] = {}, {}
    for n, lst in CURVES[kd].items():
        B[kd][n] = [delay(c, base_for(n, i)) for i, c in enumerate(lst)]
        POWER[kd][n] = dict(week4=float(np.median([window_rate(c, 21, 28) for c in lst])),
                            week6=float(np.median([window_rate(c, 35, 42) for c in lst])),
                            week6_targets=[window_rate(c, 35, 42) for c in lst])
results["B"] = {kd: {n: [None if not np.isfinite(x) else x for x in v] for n, v in dd.items()} for kd, dd in B.items()}
results["B_power"] = POWER
results["B_curves"] = CURVES
# initial dip under gain loss: change of single-device alarm rate in the first two weeks
dip = {}
for n, lst in CURVES["gain loss"].items():
    if n.startswith("Single device"):
        diff = np.array([np.array(c[:14]) - np.array(base_for(n, i)[:14]) for i, c in enumerate(lst)])
        dip[n] = dict(mean_change_first_2_weeks=float(diff.mean()),
                      devices_with_lower_rate=int(np.sum(diff.mean(1) < 0)), n_devices=len(lst))
results["B_dip"] = dip

# ------------------------------------------------------------------ C: real drift relative to the network
C_res = {}
for g in GAS:
    for k in DEV:
        y = X[f"Alphasense_{g}#{k}"]
        others = [f"Alphasense_{g}#{j}" for j in DEV if j != k]
        cons = ((X[others] - Xc[others].mean()) / Xc[others].std()).mean(axis=1)

        def fit(mask):
            b, a = np.polyfit(cons[mask], y[mask], 1)
            return a, b, float((y[mask] - (a + b * cons[mask])).std())

        a0, b0, s0 = fit(is_cal)
        traj = []
        for wk, grp in X.groupby(pd.Grouper(freq="2W")):
            m = X.index.isin(grp.index)
            if m.sum() < 300:
                continue
            a, b, _ = fit(m)
            traj.append((str(wk.date()), float(b / b0), float((a - a0) / s0)))
        C_res[f"{GLAB[g]} #{k}"] = traj
results["C"] = C_res

results["config"] = dict(cal_days=CAL_DAYS, nu=NU, crit=CRIT, seed=SEED)
if TAG:
    (OUT / "robustness").mkdir(exist_ok=True)
    slim = {k: results[k] for k in ["config", "B", "B_power", "B_dip", "A_summary", "rows", "cal_rows", "test_rows"]}
    with open(OUT / "robustness" / f"case_study_{TAG}.json", "w") as fh:
        json.dump(slim, fh, indent=1, default=float)
    sys.exit(0)
with open(OUT / "case_study.json", "w") as fh:
    json.dump(results, fh, indent=1, default=float)

# ------------------------------------------------------------------ figures
# Fig A: daily alarm rates, single device (median over devices) vs network, with reference CO.
fig, axs = plt.subplots(2, 1, figsize=(6.6, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 2]))
axs[0].plot(days_idx, co_daily.values, color="#666666", lw=1.4)
axs[0].set_ylabel("reference CO\n[ppb]")
axs[0].set_title("A  Real data, no injected drift: nuisance alarms during a real distribution shift")
for n, col, ls in [("Robust covariance", C["ell"], "-"), ("Isolation forest", C["if_"], "-")]:
    med = np.median(np.array([A[f"device {k}"][n] for k in DEV]), axis=0)
    axs[1].plot(days_idx, med, ls, color=col, lw=1.6, label=f"single device: {n.lower()} (median of 6)")
axs[1].plot(days_idx, A["network"]["PCA-SPE"], "-", color=C["spe"], lw=1.6, label="network: PCA-SPE")
axs[1].plot(days_idx, A["network"]["max sensor residual"], "--", color=C["dev"], lw=1.4,
            label="network: max sensor residual")
axs[1].axhline(NU, color="#999999", lw=0.8)
axs[1].set_ylabel("daily alarm rate")
axs[1].set_xlabel("days since end of calibration")
axs[1].legend(loc="upper right", fontsize=6.5)
save(fig, "case_A_nuisance")

# Fig B: mean daily alarm rate over target devices, per scenario.
order = sorted(B["offset CO"], key=lambda n: (not n.startswith("Network"), n))
show = [("Single device: Robust covariance", C["ell"], "--"), ("Single device: LOF", C["lof"], "--"),
        ("Network: Robust covariance", C["ell"], "-"), ("Network: LOF", C["lof"], "-"),
        ("Network: Autoencoder", C["ae"], "--"), ("Network: Autoencoder, weighted", C["ae"], "-"),
        ("Network: PCA-SPE", C["spe"], "-"), ("Network: max sensor residual", C["dev"], "-")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
for ax, kd in zip(axs, kinds):
    for n, col, ls in show:
        mean = np.mean(np.array(CURVES[kd][n]), axis=0)
        ax.plot(days_idx, mean, ls, color=col, lw=1.5 if ls == "-" else 1.2, label=n)
    ax.axhline(NU, color="#999999", lw=0.8)
    ax.set_title(kd + ("" if kd != "gain loss" else f" ({GAIN_RATE:.0%}/week)"))
    ax.set_xlabel("days since drift onset")
axs[0].set_ylabel("daily alarm rate (mean of 6 targets)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.5, handlelength=2.4, bbox_to_anchor=(0.5, -0.33))
fig.suptitle("B  Injected degradation on one device of the network", y=1.03, fontsize=8.5)
save(fig, "case_B_curves")

# Fig C: real gain drift relative to the network.
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
devcol = [C["ell"], C["if_"], C["svm"], C["lof"], C["spe"], C["dev"]]
for ax, g in zip(axs, GAS):
    for k, col in zip(DEV, devcol):
        tr = C_res[f"{GLAB[g]} #{k}"]
        ax.plot(range(len(tr)), [100 * (r[1] - 1) for r in tr], "-o", color=col, ms=3, lw=1.3, label=f"#{k}")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_title(GLAB[g])
    ax.set_xlabel("two-week block")
axs[0].set_ylabel("gain change vs network [%]")
axs[-1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), title="device", fontsize=6.5, title_fontsize=6.5)
fig.suptitle("C  Real drift relative to the co-located network", y=1.04, fontsize=8.5)
save(fig, "case_C_real_drift")

print(json.dumps({k: results[k] for k in ["rows", "cal_rows", "test_rows", "test_days", "A_summary", "B_dip"]},
                 indent=1))
for kd in kinds:
    print(kd)
    for n in order:
        v = np.array(B[kd][n], float)
        print(f"  {n:<36} delay median {np.median(np.where(np.isfinite(v), v, np.inf)):>6}  detected {np.isfinite(v).sum()}/{len(v)}"
              f"   rate wk4 {POWER[kd][n]['week4']:.2f}  wk6 {POWER[kd][n]['week6']:.2f}")
