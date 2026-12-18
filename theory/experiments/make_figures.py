"""Draw every figure of the paper from the stored results, in one style (figstyle.py).

Inputs: results.json (run_experiments.py), check_dip_nongaussian.json, case_study.json, tep/tep.json, care/care.json.
Usage: python make_figures.py [names...]   (default: all)
"""
import json
import sys
from pathlib import Path

import matplotlib.ticker as mt
import numpy as np
from matplotlib.lines import Line2D

import figstyle as fs
from figstyle import plt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
NU = 0.05
load = lambda p: json.loads((HERE / p).read_text())


def fmt_log(ax, axis="x"):
    f = mt.FuncFormatter(lambda v, _: f"{v:g}")
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_formatter(f)
    a.set_minor_formatter(mt.NullFormatter())


def h(name, variant=False, line=True, **kw):
    st = fs.det_style(name, variant)
    if not line:
        st["ls"] = "none"
    return Line2D([], [], label=kw.pop("label", fs.label(name)), **st, **kw)


# ------------------------------------------------------------------ synthetic: P1, P3, P7 (manuscript Fig. 1)
def fig_synthetic():
    R, N = load("results.json"), load("check_dip_nongaussian.json")
    fig = plt.figure(figsize=(fs.DOUBLE, 2.25))
    gs = fig.add_gridspec(1, 3)
    a, b, c = (fig.add_subplot(gs[0, i]) for i in range(3))
    # (a) P1: initial dip, Gaussian conditions
    P = R["P1"]
    e = np.array(P["eps"])
    for n, f in P["far"].items():
        if n == "Ideal ellipsoid":
            a.plot(e, f, color=fs.INK2, lw=fs.LW, zorder=3)
        else:
            a.plot(e, f, **fs.det_style(n), lw=fs.LW)
    ee = np.linspace(0, 0.15, 10)
    fs.theory(a, ee, NU + P["slope"] * ee)
    fs.nominal(a, NU)
    a.set(xlabel=r"uniform gain loss $\varepsilon$", ylabel="alarm rate", ylim=(0, 0.062))
    fs.panel(a, "a")
    # (b) P3: detection-time law
    P = R["P3"]
    pred = np.array(P["pred"])
    for n in ["Robust covariance", "Isolation forest"]:
        v = np.array([np.nan if x is None else x for x in P["emp"][n]])
        st = fs.det_style(n)
        b.scatter(pred, v, s=fs.S, marker=st["marker"], color=st["color"], lw=0, edgecolor="white", zorder=3)
    lim = [pred.min() * 0.7, pred.max() * 1.4]
    fs.theory(b, lim, lim)
    b.set(xscale="log", yscale="log", xlim=lim, ylim=lim,
          xlabel=r"predicted $t^\ast=\sqrt{\lambda^\ast}/\|d\|_{\Sigma^{-1}}$ [periods]",
          ylabel=r"simulated $t^\ast$ [periods]")
    for ax_ in (b.xaxis, b.yaxis):
        ax_.set_major_locator(mt.FixedLocator([0.5, 1, 2, 5, 10]))
        ax_.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax_.set_minor_formatter(mt.NullFormatter())
    fs.panel(b, "b")
    # (c) P7: dip under log-normal operating conditions
    e = np.array(N["eps"])
    c.plot(e, N["far"], color=fs.INK2, lw=fs.LW, zorder=3)
    ee = np.linspace(0, 0.06, 10)
    fs.theory(c, ee, NU + N["slope_theory"] * ee)
    fs.nominal(c, NU)
    fd = N["slope_central_fd"]
    c.text(0.03, 0.04, "slope at 0: theory " + f"{N['slope_theory']:.3f}\n" +
           "\n".join(f"finite diff. ($\\varepsilon$={float(k):g}): {v:.3f}" for k, v in fd.items()),
           transform=c.transAxes, ha="left", va="bottom", fontsize=6.5, color=fs.INK2)
    c.set(xlabel=r"uniform gain loss $\varepsilon$", ylabel="alarm rate")
    fs.panel(c, "c")
    hs = [Line2D([], [], color=fs.INK2, lw=fs.LW, label="ideal level set"), h("Robust covariance"),
          h("Isolation forest"), h("One-class SVM"), h("LOF"),
          Line2D([], [], color=fs.INK, ls="--", lw=fs.LW, label="theory")]
    fig.legend(handles=hs, loc="outside upper center", ncol=6)
    fs.save(fig, FIG / "fig_synthetic")


# ------------------------------------------------------------------ P5: redundancy (manuscript Fig. 2)
P5_ROWS = [("Single device: robust cov.", "Robust covariance", True, "single device: robust covariance"),
           ("Both: robust covariance", "Robust covariance", False, "robust covariance"),
           ("Both: PCA-SPE", "PCA-SPE", False, "PCA-SPE"),
           ("Both: PCA-SPE, autoscaled", "PCA-SPE", True, "PCA-SPE, autoscaled"),
           ("Both: autoencoder, weighted", "Autoencoder, weighted", False, "autoencoder, weighted"),
           ("Both: autoencoder", "Autoencoder", True, "autoencoder"),
           ("Both: one-class SVM", "One-class SVM", False, "one-class SVM"),
           ("Both: LOF", "LOF", False, "LOF"),
           ("Both: isolation forest", "Isolation forest", False, "isolation forest")]


def fig_p5():
    P = load("results.json")["P5"]
    fig, axs = plt.subplots(1, 2, figsize=(fs.DOUBLE, 2.35), sharey=True)
    yv = np.arange(len(P5_ROWS))[::-1]
    for ax, (cname, vals), letter in zip(axs, P["simulated"].items(), "ab"):
        fin = [v for v in vals.values() if v is not None and np.isfinite(v)]
        lo, hi = min(fin) * 0.4, max(fin) * 8
        for yy, (key, det, var, _) in zip(yv, P5_ROWS):
            st = fs.det_style(det, var)
            v = vals[key]
            if v is not None and np.isfinite(v):
                ax.plot([v], [yy], ls="none", marker=st["marker"], color=st["color"], mfc=st["mfc"], ms=fs.MS)
            else:
                sat = P["saturation_far"][cname][key]
                ax.plot([hi / 1.25], [yy], ls="none", marker=">", color=st["color"], ms=fs.MS)
                ax.text(hi / 1.45, yy, f"never (saturates at {sat:.0%})", va="center", ha="right", fontsize=6.5,
                        color=fs.INK2)
        pr = P["predicted_ellipsoid"][cname]
        ax.axvline(pr["single"], color=fs.INK, ls=":", lw=fs.LW)
        ax.axvline(pr["joint"], color=fs.INK, ls="--", lw=fs.LW)
        ax.set(xscale="log", xlim=(lo, hi), xlabel="time to 50% alarms [periods]")
        fmt_log(ax)
        ax.set_yticks(yv)
        ax.set_yticklabels([r[3] for r in P5_ROWS])
        ax.grid(axis="y", visible=False)
        ax.set_title(f"({letter}) {cname}", loc="left", fontsize=7.5, fontweight="bold", pad=3)
    hs = [Line2D([], [], color=fs.INK, ls=":", lw=fs.LW, label="theory, ellipsoid on one device"),
          Line2D([], [], color=fs.INK, ls="--", lw=fs.LW, label="theory, ellipsoid on both devices")]
    fig.legend(handles=hs, loc="outside upper center", ncol=2)
    fs.save(fig, FIG / "fig_p5_redundancy")


# ------------------------------------------------------------------ P2, P4, P6 (extended version only)
def fig_p2():
    P = load("results.json")["P2"]
    D, d = np.array(P["D"]), np.array(P["d"])
    fig, axs = plt.subplots(1, 2, figsize=(fs.DOUBLE, 2.3), sharey=True)
    for ax, F, t, letter in zip(axs, [P["F_ell"], P["F_if"]], ["ideal interval", "isolation forest"], "ab"):
        im = ax.pcolormesh(d, D, np.array(F), cmap="Blues", vmin=0, vmax=1, shading="nearest", rasterized=True)
        ax.plot(P["s"] * P["mu"] * (1 - D), D, color=fs.INK, lw=fs.LW)
        ax.plot(-P["s"] * P["mu"] * np.log(D), D, color=fs.INK, ls="--", lw=fs.LW)
        ax.set(xlabel="offset drift $d$ over one period", xlim=(d[0], d[-1]))
        ax.grid(False)
        ax.set_title(f"({letter}) {t}", loc="left", fontsize=7.5, fontweight="bold", pad=3)
    axs[0].set_ylabel("gain factor $D$ over one period")
    fig.colorbar(im, ax=axs, shrink=0.9, pad=0.02).set_label("alarm rate")
    hs = [Line2D([], [], color=fs.INK, lw=fs.LW, label=r"exact cancellation: $d=s\mu(1-D)$"),
          Line2D([], [], color=fs.INK, ls="--", lw=fs.LW, label=r"first order: $d=-s\mu\ln D$")]
    fig.legend(handles=hs, loc="outside upper center", ncol=2)
    fs.save(fig, FIG / "fig_p2_cancel")


def fig_p4():
    P = load("results.json")["P4"]
    t = np.array(P["times"])
    fig, axs = plt.subplots(1, 3, figsize=(fs.DOUBLE, 2.0), sharey=True)
    for ax, (sname, dd), letter in zip(axs, P["far"].items(), "abc"):
        for n, f in dd.items():
            ax.plot(t, f, **fs.det_style(n))
        ax.set(xlabel="time [periods]", ylim=(-0.02, 1.02))
        ax.set_title(f"({letter}) {sname}", loc="left", fontsize=7.5, fontweight="bold", pad=3)
    axs[0].set_ylabel("alarm rate")
    fig.legend(handles=[h(n) for n in dd], loc="outside upper center", ncol=3)
    fs.save(fig, FIG / "fig_p4_box")


def fig_p6():
    P = load("results.json")["P6"]
    fig, ax = plt.subplots(figsize=(fs.SINGLE, 2.4))
    ax.plot(P["W"], P["empirical"], ls="none", marker="o", color=fs.BLUE, ms=fs.MS, label="simulated (ideal ellipsoid)")
    ax.plot(P["W"], P["theory"], color=fs.BLUE, lw=fs.LW, label="noise floor (proposition)")
    fs.theory(ax, P["W"], P["iid"], label="independent samples")
    ax.set(xscale="log", yscale="log", xlabel="window length $W$ [samples]", ylabel="sd of windowed alarm rate")
    fmt_log(ax), fmt_log(ax, "y")
    fig.legend(loc="outside upper center", ncol=2)
    fs.save(fig, FIG / "fig_p6_floor")


# ------------------------------------------------------------------ sensor-network case study
CASE_SHOW = [("Robust covariance", True), ("LOF", True), ("Robust covariance", False), ("LOF", False),
             ("One-class SVM", False), ("Autoencoder", False), ("Autoencoder, weighted", False), ("PCA-SPE", False),
             ("max sensor residual", False)]


def fig_case():
    R = load("case_study.json")
    days = np.array(R["A"]["days"])
    fig = plt.figure(figsize=(fs.DOUBLE, 4.5))
    gs = fig.add_gridspec(4, 3, height_ratios=[0.55, 1.15, 1.35, 1.15])
    # (a) nuisance alarms
    a0 = fig.add_subplot(gs[0, :])
    a0.plot(days, R["A"]["co_ref"], color=fs.INK2, lw=fs.LW)
    a0.set_ylabel("ref. CO\n[ppb]")
    a0.tick_params(labelbottom=False)
    fs.panel(a0, "a")
    a1 = fig.add_subplot(gs[1, :], sharex=a0)
    D = R["A"]["daily"]
    devs = [k for k in D if k.startswith("device")]
    for n in ["Robust covariance", "Isolation forest"]:
        a1.plot(days, np.median([D[k][n] for k in devs], axis=0), **fs.det_style(n, True), ms=fs.MS, lw=fs.LW)
    for n in ["PCA-SPE", "max sensor residual"]:
        a1.plot(days, D["network"][n], **fs.det_style(n), ms=fs.MS, lw=fs.LW)
    fs.nominal(a1, NU)
    a1.set(ylabel="daily alarm rate", xlabel="days since end of calibration")
    a1.legend(handles=[h("Robust covariance", True, label="single device: robust covariance (median)"),
                       h("Isolation forest", True, label="single device: isolation forest (median)"),
                       h("PCA-SPE", label="network: PCA-SPE"), h("max sensor residual", label="network: max residual")],
              loc="center left", bbox_to_anchor=(1.01, 0.5))
    # (b) injected degradation
    kinds = list(R["B_curves"])
    ax_b = [fig.add_subplot(gs[2, 0])]
    ax_b += [fig.add_subplot(gs[2, i], sharey=ax_b[0]) for i in (1, 2)]
    for ax, kd, letter in zip(ax_b, kinds, "bcd"):
        for n, single in CASE_SHOW:
            key = ("Single device: " if single else "Network: ") + n
            mean = np.mean(np.array(R["B_curves"][kd][key], float), axis=0)
            ax.plot(np.arange(len(mean)), mean, **fs.det_style(n, single), ms=fs.MS, lw=fs.LW, markevery=3)
        fs.nominal(ax, NU)
        ax.set(ylim=(-0.02, 1.02), xlabel="days since drift onset")
        ax.set_title(f"({letter}) {kd.replace('NO2', 'NO$_2$')}",
                     loc="left", fontsize=7.5, fontweight="bold", pad=3)
        if ax is not ax_b[0]:
            ax.tick_params(labelleft=False)
    ax_b[0].set_ylabel("daily alarm rate\n(mean of 6 targets)")
    hs = [h(n, single, label=("single device: " if single else "network: ") + fs.label(n), ms=fs.MS)
          for n, single in CASE_SHOW]
    ax_b[-1].legend(handles=hs, loc="center left", bbox_to_anchor=(1.03, 0.5))
    # (e) real drift
    ax_c = [fig.add_subplot(gs[3, 0])]
    ax_c += [fig.add_subplot(gs[3, i], sharey=ax_c[0]) for i in (1, 2)]
    for ax, g, letter in zip(ax_c, ["CO", "NO$_2$", "OX"], "efg"):
        key = {"NO$_2$": "NO2"}.get(g, g)
        for k, col, mk in zip(R["devices"], fs.PALETTE, ["o", "^", "D", "v", "s", "P"]):
            tr = R["C"].get(f"{key} #{k}") or R["C"].get(f"{g} #{k}")
            ax.plot(range(len(tr)), [100 * (x[1] - 1) for x in tr], color=col, marker=mk, ms=fs.MS, lw=fs.LW,
                    label=f"device {k}")
        fs.nominal(ax, 0)
        ax.set(xlabel="two-week block")
        ax.set_title(f"({letter}) {g}", loc="left", fontsize=7.5, fontweight="bold", pad=3)
        if ax is not ax_c[0]:
            ax.tick_params(labelleft=False)
    ax_c[0].set_ylabel("gain vs network [%]")
    ax_c[-1].legend(loc="center left", bbox_to_anchor=(1.03, 0.5), ncol=2)
    fs.save(fig, FIG / "fig_case")


# ------------------------------------------------------------------ TEP and wind turbines
REACH_SHOW = ["Robust covariance", "max sensor residual", "PCA-SPE", "Autoencoder, weighted", "Autoencoder", "LOF",
              "One-class SVM", "Isolation forest", "Per-variable limits"]


def fig_reach():
    T, C = load("tep/tep.json"), load("care/care.json")
    fig, (a, b, c, d) = plt.subplots(1, 4, figsize=(fs.DOUBLE, 2.55), gridspec_kw=dict(width_ratios=[1, 1.1, 1, 1.1]))
    r = np.array(T["r"])
    lam, v, g = T["pred"]["lambda_star"], T["config"]["v_offset"], T["config"]["gain_loss"]
    ms = np.abs(np.array(T["mean_over_sd"]))
    get = lambda kind, n: np.array([np.nan if T[kind][cc][n] is None else T[kind][cc][n] for cc in T["cols"]], float)

    def diag(ax, lim, unit):
        fs.theory(ax, lim, lim, label=None)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=f"predicted $t^\\ast_{{0.5}}$ [{unit}]",
               ylabel=f"observed $t^\\ast_{{0.5}}$ [{unit}]")
        fmt_log(ax), fmt_log(ax, "y")

    # (a) TEP: theory vs observed
    diag(a, (0.15, 45), "h")
    po, pg = np.sqrt(lam) * r / v, np.sqrt(lam) * r / (g * ms)
    a.scatter(po, get("offset", "Robust covariance"), s=fs.S, marker="o", color=fs.BLUE, zorder=3, lw=0)
    mk = pg < 40
    a.scatter(pg[mk], get("gain", "Robust covariance")[mk], s=fs.S, marker="o", facecolor="white", edgecolor=fs.BLUE,
              lw=fs.MEW, zorder=3)
    a.scatter([T["pred"]["c_per_variable"] / v] * len(r), get("offset", "Per-variable limits"), s=fs.S, marker="h",
              color=fs.GREEN, zorder=2, lw=0)
    a.scatter([np.sqrt(lam) / (v * T["common_mahal_speed"])], [T["common"]["Robust covariance"]], s=(1.6 * fs.MS) ** 2, marker="*",
              color=fs.INK, zorder=4, lw=0)
    a.legend(handles=[Line2D([], [], ls="none", marker="o", color=fs.BLUE, label="offset"),
                      Line2D([], [], ls="none", marker="o", mfc="white", mec=fs.BLUE, label="gain loss"),
                      Line2D([], [], ls="none", marker="*", color=fs.INK, ms=1.6 * fs.MS, label="common mode")],
             loc="upper left", fontsize=6.3, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.3)
    fs.panel(a, "a")
    # (b) TEP: t50 vs redundancy
    o = np.argsort(r)
    NOT = 43
    rr = np.geomspace(0.04, 1.05, 60)
    b.plot(rr, np.sqrt(lam) * rr / v, color=fs.INK, ls="--", lw=fs.LW)
    for n in REACH_SHOW:
        y = get("offset", n)
        b.plot(r[o], np.where(np.isnan(y), NOT, y)[o], **fs.det_style(n), ms=fs.MS, lw=fs.LW)
    b.axhline(NOT, color=fs.REFLINE, lw=fs.LW_REF)
    b.text(0.6, NOT + 1, "not detected", fontsize=6.3, color=fs.INK2, ha="right")
    b.set(xscale="log", ylim=(0, 47), xlabel="residual sd $r_j$", ylabel="$t^\\ast_{0.5}$ [h]")
    fmt_log(b)
    fs.panel(b, "b")
    # (c) turbines: theory (fitted threshold) vs observed
    rows = []
    for d_ in C["datasets"].values():
        if "offset" not in d_:
            continue
        for j, cc in enumerate(d_["cols"]):
            rows.append((d_["r"][j], d_["pred_ellipsoid_thr"][j], d_["offset"][cc]))
    days = min(d_["test_days"] for d_ in C["datasets"].values() if "offset" in d_)
    diag(c, (0.7, 150), "days")
    pt = np.array([x[1] for x in rows])
    ot = np.array([np.nan if x[2]["Robust covariance"] is None else x[2]["Robust covariance"] for x in rows])
    c.scatter(np.maximum(pt, 0.7), np.maximum(ot, 0.7), s=fs.S_CLOUD, color=fs.BLUE, alpha=0.55, lw=0, zorder=3)
    fs.panel(c, "c")
    # (d) turbines: binned medians vs redundancy
    rc = np.array([x[0] for x in rows])
    edges = np.array([0.002, 0.01, 0.03, 0.1, 0.3, 1.0])
    mid = np.sqrt(edges[:-1] * edges[1:])
    NOTc = days + 6
    for n in REACH_SHOW:
        tv = np.array([NOTc if x[2][n] is None else x[2][n] for x in rows], float)
        y = [np.median(np.minimum(tv[(rc >= lo) & (rc < hi)], NOTc)) if ((rc >= lo) & (rc < hi)).any() else np.nan
             for lo, hi in zip(edges[:-1], edges[1:])]
        d.plot(mid, y, **fs.det_style(n), ms=fs.MS, lw=fs.LW)
    d.axhline(NOTc, color=fs.REFLINE, lw=fs.LW_REF)
    d.text(0.6, NOTc + 2.5, "not detected", fontsize=6.3, color=fs.INK2, ha="right")
    d.set(xscale="log", ylim=(0, NOTc + 12), xlabel="residual sd $r_j$", ylabel="median $t^\\ast_{0.5}$ [test days]")
    fmt_log(d)
    fs.panel(d, "d")
    hs = [h(n, ms=fs.MS) for n in REACH_SHOW] + [Line2D([], [], color=fs.INK, ls="--", lw=fs.LW, label="theory")]
    fig.legend(handles=hs, loc="outside upper center", ncol=5)
    fs.save(fig, FIG / "fig_reach")


def fig_certify():
    R = load("certify.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(fs.SINGLE, 1.78))
    st = dict(s=fs.S, marker="s", color=fs.MAGENTA, lw=0, zorder=3)

    def diag(ax, lim, unit):
        fs.theory(ax, lim, lim, label=None)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=f"certified $\\bar t_j$ [{unit}]",
               ylabel=f"observed $t^\\ast_{{0.5}}$ [{unit}]")
        fmt_log(ax), fmt_log(ax, "y")

    t = R["tep"]
    c, o = np.array(t["cert_fitted"]), np.array([np.nan if x is None else x for x in t["obs"]["fitted"]], float)
    diag(a, (0.8, 45), "h")
    a.scatter(c[c < 40], o[c < 40], **st)
    fs.panel(a, "a")
    C, N = R["care"]["datasets"], R["care"]["normal"]
    c = np.concatenate([C[str(e)]["cert_fitted"] for e in N])
    o = np.array(sum([C[str(e)]["obs"] for e in N], []), float)
    diag(b, (0.4, 150), "days")
    b.axvspan(0.4, 3, color=fs.GRID, lw=0, zorder=0)
    b.text(0.5, 90, "below\nresolution", fontsize=6.3, color=fs.INK2, va="top")
    b.scatter(c, np.maximum(o, 0.45), **(st | dict(s=fs.S_CLOUD, alpha=0.5)))
    fs.panel(b, "b")
    fs.save(fig, FIG / "fig_certify")


def fig_ageing():
    R = load("real_ageing.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(fs.DOUBLE, 2.05), gridspec_kw=dict(width_ratios=[1.35, 1]))
    gas = [("CO-B41", "CO", fs.BLUE), ("NO2-B43F", "NO$_2$", fs.ORANGE), ("OX-B431", "OX", fs.AQUA)]
    devs = R["devices"]
    x0 = 0
    ticks, labs = [], []
    for g, lab, col in gas:
        v = [R["drift"][f"Alphasense_{g}#{k}"]["gain_pct_per_month"] for k in devs]
        xs = x0 + np.arange(len(devs))
        a.bar(xs, v, color=col, width=0.75, label=lab)
        a.hlines(np.mean(v), xs[0] - 0.4, xs[-1] + 0.4, color=fs.INK, lw=fs.LW, ls="--")
        ticks += list(xs); labs += [str(k) for k in devs]
        x0 += len(devs) + 1.5
    a.axhline(0, color=fs.REFLINE, lw=fs.LW_REF)
    a.set_xticks(ticks, labs, fontsize=6.3)
    a.set(xlabel="device", ylabel="gain trend [%/month]")
    a.grid(axis="x", visible=False)
    a.legend(loc="lower left", ncol=3, fontsize=6.5)
    fs.panel(a, "a")
    dd = R["daily"]
    b.plot(dd["day"], dd["obs"], color=fs.MAGENTA, marker="s", ms=fs.MS, lw=fs.LW, label="observed")
    b.plot(dd["day"], dd["emp"], color=fs.INK, ls="--", lw=fs.LW, label="predicted from reference drift")
    fs.nominal(b, 0.05)
    b.set(xlabel="day", ylabel="daily alarm rate", ylim=(0, 0.3))
    b.legend(loc="upper left", fontsize=6.5)
    fs.panel(b, "b")
    fs.save(fig, FIG / "fig_ageing")


# ------------------------------------------------------------------ intuition: the running example (two sensors, one condition)
def fig_intuition():
    """Two sensors read one concentration x in [0, 1]: y = s x + noise, s = (1, 0.8). Geometry of Levels 0 and 2."""
    rng = np.random.default_rng(1)
    s = np.array([1.0, 0.8])
    sig, n = 0.025, 220
    x = rng.uniform(0, 1, n)
    noise = lambda: sig * rng.standard_normal((n, 2))
    Y0 = np.outer(x, s) + noise()
    u = s / np.linalg.norm(s)                      # manifold direction
    nrm = np.array([u[1], -u[0]])                  # off-manifold direction, pointing down-right
    seg = np.outer([0, 1], s)
    fig, axs = plt.subplots(1, 3, figsize=(fs.DOUBLE, 2.25))
    grey = dict(s=fs.S_CLOUD, color="#c4c4c4", lw=0, label="healthy", zorder=1)
    arrow = lambda a, p, q, c, lw=fs.LW, ls="-": a.annotate(
        "", xy=q, xytext=p, zorder=5,
        arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=7))
    for a in axs:
        a.plot(*seg.T, color=fs.INK, lw=fs.LW, zorder=3)
        a.set(xlabel="sensor 1", ylabel="sensor 2", xlim=(-0.1, 1.35), ylim=(-0.1, 1.2), aspect="equal")
        a.set_xticks([0, 0.5, 1]); a.set_yticks([0, 0.5, 1])
        a.grid(False)
    txt = dict(fontsize=6.3, zorder=6)
    # (a) uniform gain loss = a lower concentration
    a = axs[0]
    a.scatter(*Y0.T, **grey)
    Y1 = 0.6 * np.outer(x, s) + noise()
    a.scatter(*Y1.T, s=fs.S_CLOUD, color=fs.BLUE, lw=0, label="both gains $\\times0.6$", zorder=2)
    arrow(a, s + 0.06 * nrm, 0.6 * s + 0.06 * nrm, fs.BLUE)
    a.text(-0.05, 0.60, "manifold $\\mathcal{M}$:\nwhat changes of the\nconditions can do", color=fs.INK, **txt)
    a.text(0.55, 0.02, "degraded data = healthy\ndata at a lower\nconcentration: Level 0", color=fs.BLUE, **txt)
    a.legend(loc="upper left", fontsize=6.3, markerscale=fs.MS / np.sqrt(fs.S_CLOUD), handletextpad=0.2)
    fs.panel(a, "a")
    # (b) offset on sensor 1: on- and off-manifold parts
    a = axs[1]
    a.scatter(*Y0.T, **grey)
    dlt = np.array([0.3, 0.0])
    a.scatter(*(Y0 + dlt).T, s=fs.S_CLOUD, color=fs.ORANGE, lw=0, label="offset $\\delta$ on sensor 1", zorder=2)
    p0 = 0.5 * s
    on = (dlt @ u) * u
    arrow(a, p0, p0 + dlt, fs.INK)
    arrow(a, p0, p0 + on, fs.INK2, lw=fs.LW)
    arrow(a, p0 + on, p0 + dlt, fs.RED, lw=fs.LW)
    a.text(-0.05, 0.62, "along $\\mathcal{M}$: looks like\na change of\nconditions", color=fs.INK2, **txt)
    a.text(0.70, 0.08, "off $\\mathcal{M}$: $c=P_\\perp\\delta$,\nthe only part a\nmethod can see", color=fs.RED, **txt)
    a.legend(loc="upper left", fontsize=6.3, markerscale=fs.MS / np.sqrt(fs.S_CLOUD), handletextpad=0.2)
    fs.panel(a, "b")
    # (c) thin and thick regions, and their reach
    a = axs[2]
    a.scatter(*Y0.T, **grey)
    w_thin = 2 * sig
    for sgn in (1, -1):
        a.plot(*(seg + sgn * w_thin * nrm).T, color=fs.MAGENTA, lw=fs.LW, zorder=4)
    a.plot([], [], color=fs.MAGENTA, lw=fs.LW, label="residual test: thin")
    cen, half, w_thick = 0.5 * s, 0.5 * np.linalg.norm(s) + 0.1, 0.17
    t = np.linspace(0, 2 * np.pi, 200)
    ell = cen + np.outer(half * np.cos(t), u) + np.outer(w_thick * np.sin(t), nrm)
    a.plot(*ell.T, color=fs.AQUA, lw=fs.LW, ls="--", label="learned region: thick", zorder=4)
    q = 0.75 * s
    arrow(a, q, q + w_thin * nrm, fs.MAGENTA, lw=fs.LW)
    q2 = 0.3 * s
    arrow(a, q2, q2 + w_thick * nrm, fs.AQUA, lw=fs.LW)
    a.text(0.62, -0.04, "reach: how far data must\nmove off $\\mathcal{M}$ before\nalarms; time = reach/speed",
           color=fs.INK, **txt)
    a.legend(loc="upper left", fontsize=6.3, markerscale=fs.MS / np.sqrt(fs.S_CLOUD), handletextpad=0.4)
    fs.panel(a, "c")
    fs.save(fig, FIG / "fig_intuition")

def fig_monitoring():
    """10-page version: initial dip, redundancy (TEP) and certificates (TEP, turbines) in one row."""
    R, T, Ce = load("results.json"), load("tep/tep.json"), load("certify.json")
    fig, (a, b, c, d) = plt.subplots(1, 4, figsize=(fs.DOUBLE, 2.3), gridspec_kw=dict(width_ratios=[1, 1.1, 1, 1]))
    # (a) P1: initial dip under uniform gain loss
    P = R["P1"]
    e = np.array(P["eps"])
    for n, f in P["far"].items():
        if n == "Ideal ellipsoid":
            a.plot(e, f, color=fs.INK2, lw=fs.LW, zorder=3)
        else:
            a.plot(e, f, **fs.det_style(n), lw=fs.LW)
    ee = np.linspace(0, 0.15, 10)
    fs.theory(a, ee, NU + P["slope"] * ee)
    fs.nominal(a, NU)
    a.set(xlabel=r"uniform gain loss $\varepsilon$", ylabel="alarm rate", ylim=(0, 0.062))
    fs.panel(a, "a")
    # (b) TEP: time to 50% alarms against the residual spread
    r = np.array(T["r"])
    lam, v = T["pred"]["lambda_star"], T["config"]["v_offset"]
    get = lambda n: np.array([np.nan if T["offset"][cc][n] is None else T["offset"][cc][n] for cc in T["cols"]], float)
    o = np.argsort(r)
    NOT = 43
    rr = np.geomspace(0.04, 1.05, 60)
    b.plot(rr, np.sqrt(lam) * rr / v, color=fs.INK, ls="--", lw=fs.LW)
    for n in REACH_SHOW:
        y = get(n)
        b.plot(r[o], np.where(np.isnan(y), NOT, y)[o], **fs.det_style(n), ms=fs.MS, lw=fs.LW)
    b.axhline(NOT, color=fs.REFLINE, lw=fs.LW_REF)
    b.text(0.6, NOT + 1, "not detected", fontsize=6.3, color=fs.INK2, ha="right")
    b.set(xscale="log", ylim=(0, 47), xlabel="residual sd $r_j$", ylabel="$t^\\ast_{0.5}$ [h]")
    fmt_log(b)
    fs.panel(b, "b")
    # (c), (d) certified versus observed times of the whitened residual test
    st = dict(s=fs.S, marker="s", color=fs.MAGENTA, lw=0, zorder=3)

    def diag(ax, lim, unit):
        fs.theory(ax, lim, lim, label=None)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=f"certified $\\bar t_j$ [{unit}]",
               ylabel=f"observed $t^\\ast_{{0.5}}$ [{unit}]")
        fmt_log(ax), fmt_log(ax, "y")

    t = Ce["tep"]
    cc_, oo = np.array(t["cert_fitted"]), np.array([np.nan if x is None else x for x in t["obs"]["fitted"]], float)
    diag(c, (0.8, 45), "h")
    c.scatter(cc_[cc_ < 40], oo[cc_ < 40], **st)
    fs.panel(c, "c")
    C, N = Ce["care"]["datasets"], Ce["care"]["normal"]
    cc_ = np.concatenate([C[str(k)]["cert_fitted"] for k in N])
    oo = np.array(sum([C[str(k)]["obs"] for k in N], []), float)
    diag(d, (0.4, 150), "days")
    d.axvspan(0.4, 3, color=fs.GRID, lw=0, zorder=0)
    d.text(0.5, 90, "below\nresolution", fontsize=6.3, color=fs.INK2, va="top")
    d.scatter(cc_, np.maximum(oo, 0.45), **(st | dict(s=fs.S_CLOUD, alpha=0.5)))
    fs.panel(d, "d")
    hs = [Line2D([], [], color=fs.INK2, lw=fs.LW, label="ideal level set")] + [h(n, ms=fs.MS) for n in REACH_SHOW] + [
        Line2D([], [], ls="none", marker="s", color=fs.MAGENTA, label="residual test"),
        Line2D([], [], color=fs.INK, ls="--", lw=fs.LW, label="theory")]
    fig.legend(handles=hs, loc="outside upper center", ncol=6, columnspacing=0.9, handlelength=1.6)
    fs.save(fig, FIG / "fig_monitoring")


ALL = dict(intuition=fig_intuition, synthetic=fig_synthetic, p5=fig_p5, p2=fig_p2, p4=fig_p4, p6=fig_p6, case=fig_case, reach=fig_reach, certify=fig_certify, ageing=fig_ageing, monitoring=fig_monitoring)
if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        try:
            ALL[name]()
            print("ok", name)
        except (FileNotFoundError, KeyError) as ex:
            print("skipped", name, repr(ex))
