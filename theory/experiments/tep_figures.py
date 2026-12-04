"""Figure for the Tennessee Eastman case study (reads tep/tep.json written by tep_study.py)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
C = dict(ell="#257de0", if_="#f47230", svm="#00b894", lof="#f2a600", spe="#ee7fac", res="#c2185b", ae="#8b5cf6",
         pv="#555555")
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})
R = json.loads((HERE / "tep" / "tep.json").read_text())
cols, r = R["cols"], np.array(R["r"])
lam, v, g = R["pred"]["lambda_star"], R["config"]["v_offset"], R["config"]["gain_loss"]
ms = np.abs(np.array(R["mean_over_sd"]))
get = lambda kind, n: np.array([np.nan if R[kind][c][n] is None else R[kind][c][n] for c in cols], float)

fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(width_ratios=[1, 1.35]))
# (a) predicted vs observed
lim = (0.15, 45)
a.plot(lim, lim, color="#999999", lw=0.8, zorder=0)
po, pg = np.sqrt(lam) * r / v, np.sqrt(lam) * r / (g * ms)
a.scatter(po, get("offset", "Robust covariance"), s=14, color=C["ell"], label="robust cov., offset", zorder=3)
mg = pg < 40
a.scatter(pg[mg], get("gain", "Robust covariance")[mg], s=16, marker="^", facecolor="white", edgecolor=C["ell"],
          label="robust cov., gain loss", zorder=3)
a.scatter([np.sqrt(lam) / (v * R["common_mahal_speed"])], [R["common"]["Robust covariance"]], s=40, marker="*",
          color=C["res"], label="robust cov., common-mode", zorder=4)
a.scatter([R["pred"]["c_per_variable"] / v] * 22, get("offset", "Per-variable limits"), s=12, marker="s",
          color=C["pv"], label="per-variable limits, offset", zorder=2)
a.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="predicted $t^\\ast_{0.5}$ [h]",
      ylabel="observed $t^\\ast_{0.5}$ [h]", title="(a) Time to failure: theory vs. TEP")
a.legend(loc="lower right", bbox_to_anchor=(1.02, 0.0))
# (b) observed time vs redundancy
o = np.argsort(r)
rr = np.linspace(0.04, 1.05, 100)
b.plot(rr, np.sqrt(lam) * rr / v, color=C["ell"], lw=0.8, ls="--", label="theory, ellipsoid")
for n, c, m in [("Robust covariance", C["ell"], "o"), ("max sensor residual", C["res"], "D"), ("PCA-SPE", C["spe"], "v"),
                ("Autoencoder, weighted", C["ae"], "s"), ("Autoencoder", C["ae"], "x"), ("LOF", C["lof"], "<"),
                ("One-class SVM", C["svm"], ">"), ("Per-variable limits", C["pv"], ".")]:
    y = get("offset", n)
    y = np.where(np.isnan(y), 41.5, y)
    b.plot(r[o], y[o], marker=m, ms=3.2, lw=0.7, color=c, label=n.replace("max sensor residual", "max residual"),
           mfc="white" if n == "Autoencoder" else c)
b.axhline(41.5, color="#bbbbbb", lw=0.6)
b.text(0.045, 42.6, "not detected in 40 h (isolation forest: all sensors)", fontsize=6, color="#666666")
b.set(xscale="log", xlabel="residual sd of sensor given the others, $r_j$ (signal sd = 1)", ylabel="$t^\\ast_{0.5}$ [h]",
      ylim=(0, 46), title="(b) Offset drift, one sensor at a time")
b.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.tight_layout()
fig.savefig(HERE / "figures" / "tep_reach.pdf")
fig.savefig(HERE / "figures" / "tep_reach.png")
print("saved")
