"""Summary of the wind-turbine case study (reads care/care.json written by care_study.py)."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "care" / "care.json").read_text())
D = {int(k): v for k, v in R["datasets"].items()}
lab = {int(k): v for k, v in R["labels"].items()}
NAMES = list(next(iter(D.values()))["level"])
V = R["config"]["v"]
normal = [e for e in D if lab[e] == "normal"]
anom = [e for e in D if lab[e] == "anomaly"]
H = 999.0   # not detected


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


out = {"level_interleaved": {}, "level_ordered": {}, "null_max_smoothed": {}, "event": {}, "offset": {}}
for n in NAMES:
    out["level_interleaved"][n] = float(np.mean([D[e]["level"][n] for e in D]))
    out["level_ordered"][n] = float(np.median([D[e]["ordered_level"][n] for e in D]))
    out["null_max_smoothed"][n] = float(np.max([D[e]["null_max_smoothed"][n] for e in normal]))
    a = [D[e]["event_rate"][n] for e in anom if "event_rate" in D[e]]
    b = [D[e]["event_rate"][n] for e in normal if "event_rate" in D[e]]
    out["event"][n] = dict(anomaly_mean=float(np.mean(a)), normal_mean=float(np.mean(b)), auc=auc(a, b),
                           anomaly_above_max_normal=int(np.sum(np.array(a) > max(b))))

# offset drift: pairs (dataset, signal)
rows = []
for e in normal:
    d = D[e]
    for j, c in enumerate(d["cols"]):
        o = d["offset"][c]
        rows.append(dict(e=e, c=c, r=d["r"][j], pred=d["pred_ellipsoid"][j], pred_thr=d["pred_ellipsoid_thr"][j],
                         **{n: (H if o[n] is None else o[n]) for n in NAMES}))
r = np.array([x["r"] for x in rows])
pred = np.array([x["pred"] for x in rows])
pred_thr = np.array([x["pred_thr"] for x in rows])
T = {n: np.array([x[n] for x in rows]) for n in NAMES}
days = min(D[e]["test_days"] for e in normal)
det = {n: T[n] < H for n in NAMES}
ell = T["Robust covariance"]
m = det["Robust covariance"] & (pred < days)
out["offset"]["n_pairs"] = len(rows)
out["offset"]["ratio_obs_pred_ellipsoid"] = dict(median=float(np.median(ell[m] / pred[m])),
                                                q10=float(np.quantile(ell[m] / pred[m], .1)),
                                                q90=float(np.quantile(ell[m] / pred[m], .9)),
                                                spearman=float(np.corrcoef(np.argsort(np.argsort(ell[m])),
                                                                           np.argsort(np.argsort(pred[m])))[0, 1]))
mt = det["Robust covariance"] & (pred_thr < days) & (pred_thr > 1)
out["offset"]["ratio_obs_pred_ellipsoid_fitted_threshold"] = dict(
    median=float(np.median(ell[mt] / pred_thr[mt])), q10=float(np.quantile(ell[mt] / pred_thr[mt], .1)),
    q90=float(np.quantile(ell[mt] / pred_thr[mt], .9)), n=int(mt.sum()))
out["thr_over_chi2"] = float(np.median([D[e]["thr_robust_cov"] / D[e]["chi2_quantile"] for e in normal]))
groups = {"r<0.03": r < 0.03, "0.03-0.1": (r >= 0.03) & (r < 0.1), "0.1-0.3": (r >= 0.1) & (r < 0.3), "r>=0.3": r >= 0.3}
out["offset"]["median_t50_by_r"] = {g: {n: float(np.median(T[n][mk])) for n in NAMES} | {"count": int(mk.sum())}
                                   for g, mk in groups.items()}
out["offset"]["detected_frac"] = {n: float(det[n].mean()) for n in NAMES}
(HERE / "care" / "summary.json").write_text(json.dumps(out, indent=1))

print("levels (interleaved / time-ordered median):")
for n in NAMES:
    print(f"  {n:<24} {out['level_interleaved'][n]:.3f}  {out['level_ordered'][n]:.3f}  null max smoothed "
          f"{out['null_max_smoothed'][n]:.2f}")
print("offset: obs/pred ellipsoid (chi2 threshold)", out["offset"]["ratio_obs_pred_ellipsoid"])
print("offset: obs/pred ellipsoid (fitted threshold)", out["offset"]["ratio_obs_pred_ellipsoid_fitted_threshold"],
      "threshold / chi2 quantile", round(out["thr_over_chi2"], 1))
print("median t50 [test days] by redundancy (999 = not detected):")
for g, v in out["offset"]["median_t50_by_r"].items():
    print(f"  {g:<9} n={v['count']:<4}", "  ".join(f"{n[:10]}={v[n]:.0f}" for n in NAMES))
print("detected fraction:", {n[:10]: round(v, 2) for n, v in out["offset"]["detected_frac"].items()})
print("event windows (anomaly mean / normal mean / AUC / #anomaly above max normal):")
for n in NAMES:
    v = out["event"][n]
    print(f"  {n:<24} {v['anomaly_mean']:.3f} {v['normal_mean']:.3f} {v['auc']:.2f} {v['anomaly_above_max_normal']}")
