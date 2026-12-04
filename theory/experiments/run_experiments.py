"""Numerical validation of the detectability paper (predictions P1-P6).

Usage:  python run_experiments.py [--quick] [--only p1,p5]
Writes figures to ./figures and numbers to ./results.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2, ncx2, norm
from scipy.optimize import brentq
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

QUICK = "--quick" in sys.argv
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
NU = 0.05
SEED = 0

# ---------------------------------------------------------------- style
C = dict(ell="#257de0", if_="#f47230", svm="#00b894", lof="#f2a600", spe="#ee7fac", dev="#008a17",
         ae="#8b5cf6")
TEXT, GRID = "#333333", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "axes.edgecolor": "#999999", "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


# ---------------------------------------------------------------- model
# Generic linear sensor array: three latent variables, three sensors, cross-sensitivity on sensor 3.
S3 = np.array([[0.50, 0.00, 0.00],
               [0.00, -0.40, 0.00],
               [0.00, -0.50, -0.50]])
MUX = np.array([263.0, 10.9, 22.1])
SDX = np.array([237.0, 7.5, 11.5])
SIGX = np.diag(SDX ** 2)
SIGX[1, 2] = SIGX[2, 1] = 0.3 * SDX[1] * SDX[2]
SIGMA = 2.0
Z3 = np.array([-100.0, 20.0, 30.0])


def lam_star(m, nu, alpha):
    q = chi2.ppf(1 - nu, m)
    return brentq(lambda L: ncx2.sf(q, m, L) - alpha, 1e-9, 1e5)


def sample_x(rng, n):
    return MUX + rng.standard_normal((n, 3)) @ np.linalg.cholesky(SIGX).T


def signals(x, S, z, rng):
    return x @ S.T + z + SIGMA * rng.standard_normal((x.shape[0], S.shape[0]))


class Ellipsoid:
    """Exact Gaussian level set (the ideal region)."""
    def __init__(self, mu, Sig, nu=NU):
        self.mu, self.Si, self.q = mu, np.linalg.inv(Sig), chi2.ppf(1 - nu, len(mu))

    def alarm(self, Y):
        D = Y - self.mu
        return np.einsum("ij,jk,ik->i", D, self.Si, D) > self.q


class Learned:
    """Wrap an sklearn novelty detector; standardise with calibration statistics."""
    def __init__(self, kind, Ycal, nu=NU, seed=SEED):
        self.sc = StandardScaler().fit(Ycal)
        X = self.sc.transform(Ycal)
        if kind == "ee":
            self.m = EllipticEnvelope(contamination=nu, random_state=seed)
        elif kind == "if":
            self.m = IsolationForest(n_estimators=200, contamination=nu, random_state=seed, n_jobs=-1)
        elif kind == "svm":
            self.m = OneClassSVM(kernel="rbf", gamma="scale", nu=nu)
        elif kind == "lof":
            self.m = LocalOutlierFactor(n_neighbors=50, contamination=nu, novelty=True, n_jobs=-1)
        self.m.fit(X)

    def alarm(self, Y):
        return self.m.predict(self.sc.transform(Y)) == -1


class Autoencoder:
    """MLP autoencoder (tanh, bottleneck k) on standardised signals; alarm when the reconstruction
    error exceeds its (1-nu) quantile on held-out calibration data (last third)."""
    def __init__(self, Ycal, k, hidden=32, nu=NU, seed=SEED, weighted=False):
        from sklearn.neural_network import MLPRegressor
        nfit = int(len(Ycal) * 2 / 3)
        self.sc = StandardScaler().fit(Ycal[:nfit])
        X = self.sc.transform(Ycal[:nfit])
        self.m = MLPRegressor(hidden_layer_sizes=(hidden, k, hidden), activation="tanh", alpha=1e-4,
                              max_iter=3000, tol=1e-6, n_iter_no_change=50, random_state=seed).fit(X, X)
        # weighted: divide each channel's reconstruction error by its residual sd on the fit data
        self.w = 1.0 / (self.m.predict(X) - X).std(0) if weighted else np.ones(X.shape[1])
        self.lim = np.quantile(self.err(Ycal[nfit:]), 1 - nu)

    def err(self, Y):
        X = self.sc.transform(Y)
        R = (self.m.predict(X) - X) * self.w
        return np.einsum("ij,ij->i", R, R)

    def alarm(self, Y):
        return self.err(Y) > self.lim


class SPE:
    """PCA residual (Q/SPE) monitor with an empirical (1-nu) limit; autoscale=True fits PCA on
    signals standardised to unit variance (common MSPM practice)."""
    def __init__(self, Ycal, k, nu=NU, autoscale=False):
        self.mu = Ycal.mean(0)
        self.sd = Ycal.std(0) if autoscale else np.ones(Ycal.shape[1])
        U, s, Vt = np.linalg.svd((Ycal - self.mu) / self.sd, full_matrices=False)
        self.P = np.eye(Ycal.shape[1]) - Vt[:k].T @ Vt[:k]
        self.lim = np.quantile(self._q(Ycal), 1 - nu)

    def _q(self, Y):
        R = ((Y - self.mu) / self.sd) @ self.P
        return np.einsum("ij,ij->i", R, R)

    def alarm(self, Y):
        return self._q(Y) > self.lim


results = {}
t_start = time.time()

# ================================================================ P1: initial dip
def p1():
    rng = np.random.default_rng(SEED)
    Ncal, Nev = (3000, 20000) if not QUICK else (1500, 5000)
    mu = S3 @ MUX + Z3
    Sig = S3 @ SIGX @ S3.T + SIGMA ** 2 * np.eye(3)
    q = chi2.ppf(1 - NU, 3)
    K = np.trace(np.linalg.inv(Sig) @ S3 @ SIGX @ S3.T)
    slope = -2 * q * chi2.pdf(q, 3) * K / 3
    Ycal = signals(sample_x(rng, Ncal), S3, Z3, rng)
    dets = {"Ideal ellipsoid": Ellipsoid(mu, Sig), "Robust covariance": Learned("ee", Ycal),
            "Isolation forest": Learned("if", Ycal), "One-class SVM": Learned("svm", Ycal),
            "LOF": Learned("lof", Ycal)}
    eps = np.linspace(0, 0.6, 13)
    xe = sample_x(rng, Nev)
    noise = SIGMA * rng.standard_normal((Nev, 3))
    far = {k: [] for k in dets}
    for e in eps:
        Y = xe @ ((1 - e) * S3).T + Z3 + noise          # common random numbers across eps
        for k, d in dets.items():
            far[k].append(float(d.alarm(Y).mean()))
    results["P1"] = dict(eps=eps.tolist(), far=far, slope=slope, trK=K)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    cols = [C["ell"], C["ell"], C["if_"], C["svm"], C["lof"]]
    sty = ["-", "--", "-", "-", "-"]
    mk = ["o", "s", "^", "D", "v"]
    for (k, f), c, s_, m_ in zip(far.items(), cols, sty, mk):
        ax.plot(eps, f, s_, color=c, marker=m_, ms=3.5, label=k)
    ee = np.linspace(0, 0.15, 10)
    ax.plot(ee, NU + slope * ee, ":", color=TEXT, lw=1.2, label="first-order theory")
    ax.axhline(NU, color="#999999", lw=0.8)
    ax.set_xlabel(r"uniform gain loss $\varepsilon$")
    ax.set_ylabel("alarm rate")
    ax.set_title("P1  Gain loss first lowers the alarm rate")
    ax.legend(loc="upper right", ncol=1)
    save(fig, "p1_dip")


# ================================================================ P2: cancellation line
def p2():
    rng = np.random.default_rng(SEED + 1)
    s, mu, sd, z = 0.5, 100.0, 20.0, -20.0     # a single-variable sensor with moderate relative spread
    Nev = 20000 if not QUICK else 5000
    x = mu + sd * rng.standard_normal(Nev)
    e = SIGMA * rng.standard_normal(Nev)
    m0, s0 = s * mu + z, np.sqrt((s * sd) ** 2 + SIGMA ** 2)
    zq = norm.ppf(1 - NU / 2)
    xc = mu + sd * rng.standard_normal(3000)
    Ycal = (s * xc + z + SIGMA * rng.standard_normal(3000))[:, None]
    iso = Learned("if", Ycal)
    Ds = np.linspace(0.5, 1.0, 41)
    ds = np.linspace(-20, 50, 71)           # offset drift per period (signal units)
    F_ell = np.zeros((len(Ds), len(ds)))
    F_if = np.zeros_like(F_ell)
    for i, D in enumerate(Ds):
        for j, d in enumerate(ds):
            y = s * D * x + z + d + e       # state after one period (t/T = 1)
            F_ell[i, j] = np.mean(np.abs(y - m0) > zq * s0)
            F_if[i, j] = iso.alarm(y[:, None]).mean()
    results["P2"] = dict(D=Ds.tolist(), d=ds.tolist(),
                         far_ell_on_line_max=float(max(
                             np.mean(np.abs(s * D * x + z + s * mu * (1 - D) + e - m0) > zq * s0) for D in Ds)))
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, F, title in zip(axs, [F_ell, F_if], ["Ideal interval", "Isolation forest"]):
        im = ax.pcolormesh(ds, Ds, F, cmap="Blues", vmin=0, vmax=1, shading="nearest", rasterized=True)
        ax.plot(s * mu * (1 - Ds), Ds, "-", color=C["if_"], lw=1.6, label=r"exact: $d=s\mu(1-D)$")
        ax.plot(-s * mu * np.log(Ds), Ds, "--", color=TEXT, lw=1.2, label=r"first order: $d=-s\mu\ln D$")
        ax.set_xlabel("offset drift $d$ over one period")
        ax.set_title(title)
        ax.grid(False)
        ax.set_xlim(ds[0], ds[-1])
    axs[0].set_ylabel("gain factor $D$ over one period")
    axs[0].legend(loc="lower left", fontsize=6.5)
    cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.02)
    cb.set_label("alarm rate")
    fig.suptitle("P2  Gain and offset drift cancel along a line", y=1.02, fontsize=8.5)
    save(fig, "p2_cancel")


# ================================================================ P3: failure-time law
def first_crossing(det, Y0, d, alpha=0.5, tmax=200.0, iters=22):
    f = lambda t: det.alarm(Y0 + t * d).mean() - alpha
    if f(tmax) < 0:
        return np.nan
    lo, hi = 0.0, tmax
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return hi


def p3():
    rng = np.random.default_rng(SEED + 2)
    n_units = 150 if not QUICK else 40
    Ycal = signals(sample_x(rng, 3000), S3, Z3, rng)
    Y0 = signals(sample_x(rng, 3000), S3, Z3, rng)
    Sig = S3 @ SIGX @ S3.T + SIGMA ** 2 * np.eye(3)
    Si = np.linalg.inv(Sig)
    ls = np.sqrt(lam_star(3, NU, 0.5))
    dets = {"Robust covariance": Learned("ee", Ycal), "Isolation forest": Learned("if", Ycal)}
    dl = np.array([50.0, 12.0, 10.0])
    D = rng.uniform(-dl, dl, (n_units, 3))
    pred = ls / np.sqrt(np.einsum("ij,jk,ik->i", D, Si, D))
    emp = {k: np.array([first_crossing(v, Y0, d) for d in D]) for k, v in dets.items()}
    res = {}
    for k, v in emp.items():
        ok = np.isfinite(v)
        r = v[ok] / pred[ok]
        res[k] = dict(median_ratio=float(np.median(r)), iqr=[float(np.quantile(r, .25)), float(np.quantile(r, .75))],
                      spearman=float(np.corrcoef(np.argsort(np.argsort(v[ok])), np.argsort(np.argsort(pred[ok])))[0, 1]))
    results["P3"] = dict(sqrt_lam_star=ls, stats=res)
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    for (k, v), c, m_ in zip(emp.items(), [C["ell"], C["if_"]], ["o", "^"]):
        ax.scatter(pred, v, s=14, color=c, marker=m_, edgecolor="white", linewidth=0.5, label=k)
    lim = [np.nanmin(pred) * 0.7, np.nanmax(pred) * 1.4]
    ax.plot(lim, lim, ":", color=TEXT, lw=1.0, label="theory = simulation")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"predicted $t^\ast=\sqrt{\lambda^\ast}/\|d\|_{\Sigma^{-1}}$ [periods]")
    ax.set_ylabel(r"simulated $t^\ast$ [periods]")
    ax.set_title("P3  Fleet failure times (offset drift)")
    ax.legend(loc="upper left")
    save(fig, "p3_failure_times")


# ================================================================ P4: box calibration
def p4():
    rng = np.random.default_rng(SEED + 3)
    B = np.array([1000.0, 100.0, 100.0])
    sig_small = 0.5
    xcal = rng.uniform(0, B, (4000, 3))
    Ycal = xcal @ S3.T + Z3 + sig_small * rng.standard_normal((4000, 3))
    # Field: log-normal with the case-study moments, clipped to the box.
    lnsd = np.sqrt(np.log(1 + (SDX / MUX) ** 2)); lnmu = np.log(MUX) - lnsd ** 2 / 2
    Nev = 4000 if not QUICK else 1500
    xf = np.minimum(np.exp(lnmu + lnsd * rng.standard_normal((Nev, 3))), 0.98 * B)
    noise = sig_small * rng.standard_normal((Nev, 3))
    dets = {"Isolation forest": Learned("if", Ycal), "One-class SVM": Learned("svm", Ycal), "LOF": Learned("lof", Ycal)}
    ts = np.linspace(0, 3, 13)
    c = np.array([30.0, 3.0, 3.0])          # concentration-equivalent offset per period
    scen = {
        "gain loss only (D = 0.7)": lambda t: xf @ (S3 * 0.7 ** t).T + Z3,
        "offset into the box": lambda t: (xf + c * t) @ S3.T + Z3,
        "offset toward the zero face": lambda t: (xf - c * t) @ S3.T + Z3,
    }
    out = {}
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    for ax, (sname, fn) in zip(axs, scen.items()):
        out[sname] = {}
        for (k, d), col, m_ in zip(dets.items(), [C["if_"], C["svm"], C["lof"]], ["^", "D", "v"]):
            f = [float(d.alarm(fn(t) + noise).mean()) for t in ts]
            out[sname][k] = f
            ax.plot(ts, f, "-", color=col, marker=m_, ms=3.5, label=k)
        ax.set_title(sname)
        ax.set_xlabel("time [periods]")
        ax.set_ylim(-0.02, 1.02)
    axs[0].set_ylabel("alarm rate")
    axs[0].legend(loc="center left")
    fig.suptitle("P4  Box calibration, learned regions: offset drift flagged only toward the near face; "
                 "gain loss flagged because the regions exclude the zero corner",
                 y=1.04, fontsize=8.5)
    save(fig, "p4_box")
    results["P4"] = dict(times=ts.tolist(), far=out)


# ================================================================ P5: redundancy
def p5():
    rng = np.random.default_rng(SEED + 4)
    # Two co-located devices with different gains (unit-to-unit variability): m = 6, n = 3.
    S_b = S3 * rng.uniform(0.8, 1.2, S3.shape) * (S3 != 0)
    S_b[2, 2] = S_b[2, 1]
    S6 = np.vstack([S3, S_b]); Z6 = np.concatenate([Z3, Z3 + 15])
    Ncal = 3000 if not QUICK else 1500
    xc = sample_x(rng, Ncal); Ycal = signals(xc, S6, Z6, rng)
    x0 = sample_x(rng, 3000); Y0 = signals(x0, S6, Z6, rng)
    Sig6 = S6 @ SIGX @ S6.T + SIGMA ** 2 * np.eye(6)
    Sig3 = Sig6[:3, :3]
    dets = {
        "Single device: robust cov.": ("dev", Learned("ee", Ycal[:, :3])),
        "Both: robust covariance": ("all", Learned("ee", Ycal)),
        "Both: PCA-SPE": ("all", SPE(Ycal, k=3)),
        "Both: PCA-SPE, autoscaled": ("all", SPE(Ycal, k=3, autoscale=True)),
        "Both: isolation forest": ("all", Learned("if", Ycal)),
        "Both: one-class SVM": ("all", Learned("svm", Ycal)),
        "Both: LOF": ("all", Learned("lof", Ycal)),
        "Both: autoencoder": ("all", Autoencoder(Ycal, k=3)),
        "Both: autoencoder, weighted": ("all", Autoencoder(Ycal, k=3, weighted=True)),
    }
    cases = {"sensor 1 offset (+20/period)": 0, "sensor 2 offset (+5/period)": 1}
    rates = {0: 20.0, 1: 5.0}
    out, pred, sat = {}, {}, {}
    for cname, j in cases.items():
        d6 = np.zeros(6); d6[j] = rates[j]
        pred[cname] = dict(
            single=float(np.sqrt(lam_star(3, NU, .5)) / np.sqrt(d6[:3] @ np.linalg.solve(Sig3, d6[:3]))),
            joint=float(np.sqrt(lam_star(6, NU, .5)) / np.sqrt(d6 @ np.linalg.solve(Sig6, d6))))
        out[cname] = {}
        for k, (scope, det) in dets.items():
            Yb, dd = (Y0[:, :3], d6[:3]) if scope == "dev" else (Y0, d6)
            out[cname][k] = float(first_crossing(det, Yb, dd, tmax=500.0))
            if not np.isfinite(out[cname][k]):
                sat.setdefault(cname, {})[k] = float(det.alarm(Yb + 1e6 * dd).mean())
    results["P5"] = dict(simulated=out, predicted_ellipsoid=pred, saturation_far=sat)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    names = list(dets)
    cols = [C["dev"], C["ell"], C["spe"], C["spe"], C["if_"], C["svm"], C["lof"], C["ae"], C["ae"]]
    for ax, cname in zip(axs, cases):
        yv = np.arange(len(names))[::-1]
        fin = [v for v in out[cname].values() if np.isfinite(v)]
        xmax = max(fin) * 6
        for yy, k, col in zip(yv, names, cols):
            v = out[cname][k]
            if np.isfinite(v):
                mk = "s" if ("autoscaled" in k or "weighted" in k) else "o"
                ax.plot([v], [yy], mk, color=col, ms=6, markeredgecolor="white")
                ax.text(v * 1.15, yy, f"{v:.2g}", va="center", fontsize=6.5, color=TEXT)
            else:
                ax.plot([xmax * 0.8], [yy], ">", color=col, ms=6, markeredgecolor="white")
                ax.text(xmax * 0.7, yy, f"never (saturates at {sat[cname][k]:.0%})", va="center",
                        ha="right", fontsize=6.5, color=TEXT)
        ax.axvline(pred[cname]["single"], color=C["dev"], ls=":", lw=1.0)
        ax.axvline(pred[cname]["joint"], color=C["ell"], ls=":", lw=1.0)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(cname)
        ax.set_xlabel(r"time to 50% alarms [periods]")
        ax.set_yticks(yv); ax.set_yticklabels(names)
        ax.set_xlim(min(fin) * 0.4, xmax)
    fig.suptitle("P5  Redundancy: drift off the manifold is caught on the noise scale "
                 "(dotted: ellipsoid theory, single device / both)", y=1.04, fontsize=8.5)
    save(fig, "p5_redundancy")


# ================================================================ P6: noise floor
def p6():
    rng = np.random.default_rng(SEED + 5)
    T = 400_000 if not QUICK else 100_000
    phi = 0.97                                  # AR(1) memory per sample
    L = np.linalg.cholesky(SIGX)
    x = np.empty((T, 3)); x[0] = 0
    inn = rng.standard_normal((T, 3)) @ L.T * np.sqrt(1 - phi ** 2)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + inn[t]
    x += MUX
    Y = signals(x, S3, Z3, rng)
    Sig = S3 @ SIGX @ S3.T + SIGMA ** 2 * np.eye(3)
    a = Ellipsoid(S3 @ MUX + Z3, Sig).alarm(Y).astype(float)
    ac = a - a.mean()
    kmax = 400
    rho = np.array([np.dot(ac[:-k], ac[k:]) / np.dot(ac, ac) for k in range(1, kmax)])
    Ws = np.array([25, 50, 100, 200, 400, 800, 1600])
    emp, theo, iid = [], [], []
    p = a.mean()
    for W in Ws:
        n = T // W
        m = a[: n * W].reshape(n, W).mean(1)
        emp.append(float(m.std()))
        k = np.arange(1, min(W, kmax))
        theo.append(float(np.sqrt(p * (1 - p) / W * (1 + 2 * np.sum((1 - k / W) * rho[: len(k)])))))
        iid.append(float(np.sqrt(p * (1 - p) / W)))
    tau = 0.5 + rho.sum()
    results["P6"] = dict(W=Ws.tolist(), empirical=emp, theory=theo, iid=iid, tau_int=float(tau), phi=phi)
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    ax.plot(Ws, emp, "o", color=C["ell"], ms=5, label="simulated")
    ax.plot(Ws, theo, "-", color=C["ell"], lw=1.4, label="Prop. (noise floor)")
    ax.plot(Ws, iid, "--", color=TEXT, lw=1.0, label="independent samples")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("window length $W$ [samples]")
    ax.set_ylabel(r"sd of windowed alarm rate")
    ax.set_title(f"P6  Noise floor (AR(1), $\\tau_{{int}}\\approx${tau:.0f})")
    ax.legend(loc="lower left")
    save(fig, "p6_floor")


if __name__ == "__main__":
    ONLY = next((a.split("=", 1)[1] if "=" in a else sys.argv[sys.argv.index(a) + 1]
                 for a in sys.argv if a.startswith("--only")), None)
    if ONLY and (OUT / "results.json").exists():
        results.update(json.load(open(OUT / "results.json")))
    for f in [p1, p2, p3, p4, p5, p6]:
        if ONLY and f.__name__ not in ONLY.split(","):
            continue
        t0 = time.time()
        f()
        print(f"{f.__name__} done in {time.time() - t0:.1f}s", flush=True)

    if not ONLY:
        results["runtime_s"] = time.time() - t_start
    with open(OUT / "results.json", "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    print(json.dumps({k: v for k, v in results.items() if k in ("P3", "P5", "P6")}, indent=1, default=float)[:3000])
