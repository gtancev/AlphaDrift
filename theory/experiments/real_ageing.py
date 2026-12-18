"""Real drift against an independent reference: does Theorem 6(ii) predict the network residual test's alarms?

Data: Zimmerman et al. (2018), the six devices and the window of case_study.py (18 channels: CO, NO2, OX sensors).
  * Ground truth (uses the reference monitors): each channel is regressed over the whole period on CO_ref, NO2_ref,
    O3_ref, its device's temperature and humidity, a temperature x target-concentration term, and explicit offset and
    gain trends; the trend part is the channel's real displacement from calibration, in raw units. A "naive" variant
    (fit on the calibration days only) is kept to document how it extrapolates the temperature terms.
  * Monitor (no reference): whitened PCA residual test on the 18 channels (k = 3 gases), calibrated on the first
    two-thirds of the same days, threshold at the held-out 95 % quantile.
  * Prediction, Theorem 6(ii) with the empirical noise law: alarm probability at t = share of held-out residual vectors
    that exceed the threshold after adding the displacement delta(t). Gaussian version: noncentral chi^2_r at the
    held-out threshold.
  * Heterogeneous part of the gain trends compared with the consensus estimates of case_study.py part C.
Writes real_ageing.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "Zimmerman" / "Zimmerman2018.csv"
GAS = ["CO-B41", "NO2-B43F", "OX-B431"]
DEV = [1, 4, 7, 8, 16, 17]
START, END, CAL_DAYS, NU, K = "2016-10-30", "2017-01-08", 21, 0.05, 3
REF = ["CO_ref", "NO2_ref", "O3_ref"]

d = pd.read_csv(DATA, index_col=0, parse_dates=True).loc[START:END]
cols = [f"Alphasense_{g}#{k}" for k in DEV for g in GAS]
env = [f"{v}#{k}" for k in DEV for v in ("T", "RH")]
X = d[cols].dropna()                                       # monitor uses all rows with complete sensor data
t0 = X.index[0]
cal = X.index < t0 + pd.Timedelta(days=CAL_DAYS)
day = ((X.index - t0) / pd.Timedelta(days=1)).values

# ---------------------------------------------------------------- ground truth from the reference
# Full-period fit with explicit drift terms, so that the weather coefficients are fitted over the whole temperature
# range (no extrapolation): y = a + b'ref + c T + e RH + h (T - mean T) ref_target + o tau + g tau ref_target,
# tau = day - 10.5 (calibration centre); the h term models temperature-dependent sensitivity.
# The drift displacement is delta_j(t) = o_j tau + g_j tau ref_target(t). "naive": fit on the calibration days only and
# take the smoothed residual as displacement (extrapolates the temperature terms; kept to document the pitfall).
G = d.loc[X.index, REF + env]
okref = G.notna().all(axis=1).values
TARGET = {"CO-B41": "CO_ref", "NO2-B43F": "NO2_ref", "OX-B431": "O3_ref"}
tau = day - CAL_DAYS / 2
delta = pd.DataFrame(0.0, index=X.index, columns=cols)
naive = pd.DataFrame(np.nan, index=X.index, columns=cols)
sig_ref, drift = {}, {}
for k in DEV:
    for g in GAS:
        c = f"Alphasense_{g}#{k}"
        tg = G[TARGET[g]].values
        Tk = G[f"T#{k}"].values
        Z0 = np.column_stack([np.ones(len(X)), G[REF].values, Tk, G[f"RH#{k}"].values, (Tk - np.nanmean(Tk)) * tg])
        Z = np.column_stack([Z0, tau, tau * tg])
        y = X[c].values
        beta, *_ = np.linalg.lstsq(Z[okref], y[okref], rcond=None)
        e = y[okref] - Z[okref] @ beta
        cov = np.sum(e ** 2) / (okref.sum() - Z.shape[1]) * np.linalg.inv(Z[okref].T @ Z[okref])
        gain = beta[1 + REF.index(TARGET[g])]
        o, gg = beta[-2], beta[-1]
        tgf = pd.Series(tg).ffill().bfill().values               # gaps in the reference: carry the last value
        delta[c] = o * tau + gg * tau * tgf
        sig_ref[c] = float(np.std(e))
        drift[c] = dict(offset_per_week=float(7 * o), offset_t=float(o / np.sqrt(cov[-2, -2])),
                        gain_pct_per_month=float(100 * 30 * gg / gain), gain_t=float(gg / np.sqrt(cov[-1, -1])))
        m = cal & okref
        bn, *_ = np.linalg.lstsq(Z0[m], y[m], rcond=None)
        en = y - Z0 @ bn
        en[~okref] = np.nan
        naive[c] = pd.Series(en, index=X.index).rolling("12h", min_periods=12).median()

# ---------------------------------------------------------------- monitor: whitened PCA residual, no reference
Yc = X[cal].values
nfit = int(len(Yc) * 2 / 3)
Yf, Yh = Yc[:nfit], Yc[nfit:]
mu, sd = Yf.mean(0), Yf.std(0)
std = lambda Y: (Y - mu) / sd
_, _, Vt = np.linalg.svd(std(Yf), full_matrices=False)
P = np.eye(len(cols)) - Vt[:K].T @ Vt[:K]
e_, U = np.linalg.eigh(np.cov((std(Yf) @ P).T))
r = len(cols) - K
W = P @ (U[:, -r:] / np.sqrt(e_[-r:]))
T = lambda Z: ((Z @ W) ** 2).sum(1)
Zh = std(Yh)
c_thr = float(np.quantile(T(Zh), 1 - NU))
alarm = T(std(X.values)) > c_thr

# ---------------------------------------------------------------- prediction from the reference displacement
test = ~cal & naive.notna().all(axis=1).values             # same test rows for both ground truths
D = delta.values / sd                                      # displacement in standardised units
Dn = naive.values / sd
Rh = Zh @ W                                                # held-out residual coordinates (empirical noise law)
DW = D @ W


def pred_empirical(DWrows, chunk=400):
    out = np.empty(len(DWrows))
    for i in range(0, len(DWrows), chunk):
        S = ((Rh[None, :, :] + DWrows[i:i + chunk, None, :]) ** 2).sum(-1)
        out[i:i + chunk] = (S > c_thr).mean(1)
    return out


p_emp = np.full(len(X), np.nan)
p_emp[test] = pred_empirical(DW[test])
p_naive = np.full(len(X), np.nan)
p_naive[test] = pred_empirical((Dn @ W)[test])
lam = (DW ** 2).sum(1)
p_gau = np.full(len(X), np.nan)
p_gau[test] = stats.ncx2.sf(c_thr, r, np.maximum(lam[test], 1e-12))

dkey = np.floor(day).astype(int)

# ---------------------------------------------------------------- daily comparison
df = pd.DataFrame(dict(obs=alarm.astype(float), emp=p_emp, gau=p_gau, naive=p_naive), index=X.index)
df["day"] = dkey
df = df[test]
daily = df.groupby("day").agg(["mean", "size"])
keep = daily[("obs", "size")] >= 24
dd = pd.DataFrame({k: daily[(k, "mean")][keep] for k in ("obs", "emp", "gau", "naive")})
corr = {k: float(np.corrcoef(dd["obs"], dd[k])[0, 1]) for k in ("emp", "gau", "naive")}
mae = {k: float(np.mean(np.abs(dd["obs"] - dd[k]))) for k in ("emp", "gau", "naive")}
# heterogeneous part: gain trend relative to the mean of the same gas (off the manifold) vs the consensus estimates of
# case_study.py part C (relative gain change over the eight test weeks, no reference used)
C = json.loads((HERE / "case_study.json").read_text())["C"]
gm = {g: np.mean([drift[f"Alphasense_{g}#{k}"]["gain_pct_per_month"] for k in DEV]) for g in GAS}
lab = {"CO-B41": "CO", "NO2-B43F": "NO2", "OX-B431": "OX"}
rel_ref, rel_cons = [], []
for k in DEV:
    for g in GAS:
        blocks = C.get(f"{lab[g]} #{k}")
        if not blocks:
            continue
        months = (pd.Timestamp(blocks[-1][0]) - pd.Timestamp(blocks[0][0])).days / 30
        rel_ref.append((drift[f"Alphasense_{g}#{k}"]["gain_pct_per_month"] - gm[g]) * months)
        rel_cons.append(100 * (blocks[-1][1] / blocks[0][1] - 1))
agree = dict(pearson=float(np.corrcoef(rel_ref, rel_cons)[0, 1]),
             spearman=float(stats.spearmanr(rel_ref, rel_cons).statistic), n=len(rel_ref),
             sign_agreement=float(np.mean(np.sign(rel_ref) == np.sign(rel_cons))),
             ref=rel_ref, consensus=rel_cons)
common = {g: float(gm[g]) for g in GAS}
cal_level = float(alarm[cal][nfit:].mean())
sigd = {c: v for c, v in drift.items() if abs(v["gain_t"]) > 3 or abs(v["offset_t"]) > 3}
out = dict(devices=DEV, r=r, threshold=c_thr, thr_over_chi2=c_thr / stats.chi2.isf(NU, r), test_days=int(len(dd)),
           cal_level=cal_level, daily=dd.reset_index().to_dict(orient="list"), corr=corr, mae=mae,
           mean={k: float(dd[k].mean()) for k in ("obs", "emp", "gau", "naive")},
           max_daily={k: float(dd[k].max()) for k in ("obs", "emp", "gau", "naive")},
           drift=drift, n_drift_significant=len(sigd), sigma_ref=sig_ref, common_gain_pct_per_month=common,
           agreement_with_consensus=agree,
           whitened_displacement_end=float(np.sqrt(((D[test] @ W)[-96:] ** 2).sum(1).mean())))
(HERE / "real_ageing.json").write_text(json.dumps(out, indent=1))
print("test days", len(dd), "r", r, "thr/chi2", round(out["thr_over_chi2"], 2), "cal held-out level", round(cal_level, 3))
print("mean daily alarm rate:", {k: round(v, 3) for k, v in out["mean"].items()})
print("max daily alarm rate:", {k: round(v, 3) for k, v in out["max_daily"].items()})
print("MAE vs observed:", {k: round(v, 3) for k, v in mae.items()})
print("whitened displacement at the end (rms):", round(out["whitened_displacement_end"], 2))
print("channels with significant drift (|t|>3):", len(sigd))
print("common gain trend per gas [%/month]:", {g: round(v, 1) for g, v in common.items()})
print("relative gain change, reference vs consensus (case C): pearson", round(agree["pearson"], 2), "spearman",
      round(agree["spearman"], 2), "sign agreement", round(agree["sign_agreement"], 2), "n", agree["n"])
for c, v in sorted(drift.items(), key=lambda kv: -abs(kv[1]["gain_t"])):
    print(f"  {c[11:]:<14} gain {v['gain_pct_per_month']:+6.1f} %/month (t={v['gain_t']:+5.1f})   "
          f"offset {v['offset_per_week']:+7.2f}/week (t={v['offset_t']:+5.1f})")
