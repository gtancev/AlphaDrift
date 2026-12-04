"""Summary and figure for the wind-turbine case study (reads care/care.json written by care_study.py)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
        rows.append(dict(e=e, c=c, r=d["r"][j], pred=d["pred_ellipsoid"][j],
                         **{n: (H if o[n] is None else o[n]) for n in NAMES}))
r = np.array([x["r"] for x in rows])
pred = np.array([x["pred"] for x in rows])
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
groups = {"r<0.03": r < 0.03, "0.03-0.1": (r >= 0.03) & (r < 0.1), "0.1-0.3": (r >= 0.1) & (r < 0.3), "r>=0.3": r >= 0.3}
out["offset"]["median_t50_by_r"] = {g: {n: float(np.median(T[n][mk])) for n in NAMES} | {"count": int(mk.sum())}
                                   for g, mk in groups.items()}
out["offset"]["detected_frac"] = {n: float(det[n].mean()) for n in NAMES}
(HERE / "care" / "summary.json").write_text(json.dumps(out, indent=1))

print("levels (interleaved / time-ordered median):")
for n in NAMES:
    print(f"  {n:<24} {out['level_interleaved'][n]:.3f}  {out['level_ordered'][n]:.3f}  null max smoothed "
          f"{out['null_max_smoothed'][n]:.2f}")
print("offset: obs/pred ellipsoid", out["offset"]["ratio_obs_pred_ellipsoid"])
print("median t50 [test days] by redundancy (999 = not detected):")
for g, v in out["offset"]["median_t50_by_r"].items():
    print(f"  {g:<9} n={v['count']:<4}", "  ".join(f"{n[:10]}={v[n]:.0f}" for n in NAMES))
print("detected fraction:", {n[:10]: round(v, 2) for n, v in out["offset"]["detected_frac"].items()})
print("event windows (anomaly mean / normal mean / AUC / #anomaly above max normal):")
for n in NAMES:
    v = out["event"][n]
    print(f"  {n:<24} {v['anomaly_mean']:.3f} {v['normal_mean']:.3f} {v['auc']:.2f} {v['anomaly_above_max_normal']}")

# figure
C = dict(ell="#257de0", res="#c2185b", spe="#ee7fac", ae="#8b5cf6", lof="#f2a600", svm="#00b894", if_="#f47230",
         pv="#555555")
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 6.5, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1, 1.35]))
lim = (0.5, days)
a.plot(lim, lim, color="#999999", lw=0.8)
mm = det["Robust covariance"]
a.scatter(np.clip(pred[mm], 0.5, None), np.clip(ell[mm], 0.5, None), s=7, alpha=0.6, color=C["ell"], lw=0)
a.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="predicted $t^\\ast_{0.5}$ [test days]",
      ylabel="observed $t^\\ast_{0.5}$ [test days]", title="(a) Robust covariance: theory vs. turbines")
edges = np.array([0.002, 0.01, 0.03, 0.1, 0.3, 1.0])
mid = np.sqrt(edges[:-1] * edges[1:])
for n, c, mk in [("Robust covariance", C["ell"], "o"), ("max sensor residual", C["res"], "D"), ("PCA-SPE", C["spe"], "v"),
                 ("Autoencoder, weighted", C["ae"], "s"), ("Autoencoder", C["ae"], "x"), ("LOF", C["lof"], "<"),
                 ("One-class SVM", C["svm"], ">"), ("Isolation forest", C["if_"], "^"), ("Per-variable limits", C["pv"], ".")]:
    y = [np.median(np.minimum(T[n][(r >= lo) & (r < hi)], days + 5)) if ((r >= lo) & (r < hi)).any() else np.nan
         for lo, hi in zip(edges[:-1], edges[1:])]
    b.plot(mid, y, marker=mk, ms=3.5, lw=0.8, color=c, mfc="white" if n == "Autoencoder" else c,
           label=n.replace("max sensor residual", "max residual"))
b.axhline(days + 5, color="#bbbbbb", lw=0.6)
b.text(0.0022, days + 7, "not detected", fontsize=6, color="#666666")
b.set(xscale="log", xlabel="residual sd of signal given the others, $r_j$", ylabel="median $t^\\ast_{0.5}$ [test days]",
      ylim=(0, days + 14), title="(b) Offset drift on one signal (11 normal datasets)")
b.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.tight_layout()
fig.savefig(HERE / "figures" / "care_reach.pdf")
fig.savefig(HERE / "figures" / "care_reach.png")
