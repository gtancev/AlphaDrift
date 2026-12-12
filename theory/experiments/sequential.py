"""Sequential residual detection (Proposition "Sequential residual test"): CUSUM on the directional residual.

Part 1, synthetic: g_t = a t + xi_t, xi iid N(0,1) (the directional residual of Theorem 6 under an offset ramp,
a = v kappa / sigma per sample). One-sided CUSUM S_t = max(0, S_{t-1} + g_t - k), alarm when S_t > h, with h set for an
in-control average run length ARL0. Checks: ARL0 by simulation against the target; the median delay against the
certified bound t_0.5 (smallest t with a t(t+1)/2 - k t - h >= 0) and the alpha = 0.9 bound
(a t(t+1)/2 - k t - h >= z_0.9 sqrt(t)); the pointwise directional test at level nu for comparison, t = z_{1-nu} / a.

Part 2, closed-loop Tennessee Eastman (cached runs of tep_attribution.py; offset ramp of V calibration sd per hour on
one sensor outside the loop): the directional residual of each sensor in the whitened residual space of the condition
model, one CUSUM per sensor run in parallel (k = 0.5); thresholds set on healthy runs so that the bank raises a
false alarm in at most 5 % of 48 h runs (per-sensor 95 % quantiles of the run maximum, scaled by a common factor). The
first CUSUM to cross names the sensor. Reports the median first-alarm
time of the CUSUM over 20 runs, its certified bound t_0.5 (which does not depend on the noise variance and therefore
holds under autocorrelated residuals), and the 50 % alarm-rate time of the pointwise residual test.
Writes sequential.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
NU, K = 0.05, 0.5


def cusum_first(g, k, h):
    """First index (0-based) with CUSUM > h along axis 1, or -1; g has shape (runs, n)."""
    S = np.zeros(g.shape[0])
    first = np.full(g.shape[0], -1)
    for t in range(g.shape[1]):
        S = np.maximum(0.0, S + g[:, t] - k)
        new = (S > h) & (first < 0)
        first[new] = t
    return first


def siegmund_h(arl0, k):
    f = lambda h: (np.exp(2 * k * (h + 1.166)) - 2 * k * (h + 1.166) - 1) / (2 * k * k) - arl0
    return optimize.brentq(f, 0.01, 100)


def bound(a, k, h, z=0.0):
    """Smallest t (samples, onset after sample 0) with a t(t+1)/2 - k t - h >= z sqrt(t)."""
    t = np.arange(1, 10 ** 7, dtype=float)
    ok = a * t * (t + 1) / 2 - k * t - h >= z * np.sqrt(t)
    return float(t[np.argmax(ok)]) if ok.any() else None


def synthetic(rng):
    arl0 = 1e4
    h = siegmund_h(arl0, K)
    # in-control run length by simulation
    runs, n = 400, 200_000
    first = np.full(runs, -1)
    S = np.zeros(runs)
    for t in range(n):
        S = np.maximum(0.0, S + rng.standard_normal(runs) - K)
        new = (S > h) & (first < 0)
        first[new] = t + 1
    arl_sim = float(np.mean(np.where(first < 0, n, first)))
    out = dict(k=K, h=h, arl0_target=arl0, arl0_sim=arl_sim, rows=[])
    for a in np.logspace(-4, -1, 7):
        nmax = int(3 * (bound(a, K, h, 1.2816) or 10)) + 50
        g = a * np.arange(1, nmax + 1)[None, :] + rng.standard_normal((2000, nmax))
        f = cusum_first(g, K, h) + 1
        f = np.where(f > 0, f, nmax)
        row = dict(a=float(a), median=float(np.median(f)), q90=float(np.quantile(f, 0.9)),
                   bound50=bound(a, K, h), bound90=bound(a, K, h, stats.norm.ppf(0.9)),
                   pointwise50=float(stats.norm.ppf(1 - NU) / a))
        out["rows"].append(row)
        print({q: round(v, 4) if isinstance(v, float) else v for q, v in row.items()}, flush=True)
    print(f"h = {h:.3f}, ARL0 target {arl0:.0f}, simulated {arl_sim:.0f}")
    return out


def tep():
    import tep_attribution as ta
    calA, _ = ta.batch(None, "cal_normal")
    nfit = ta.N_CAL * 2 // 3
    Afit, Ahold = np.concatenate(calA[:nfit]), calA[nfit:]
    mu, sd = Afit.mean(0), Afit.std(0)
    std = lambda Y: (Y - mu) / sd
    Zfit = std(Afit)
    ev, V = np.linalg.eigh(np.cov(Zfit.T))
    k = int(np.searchsorted(np.cumsum(ev[::-1]) / ev.sum(), 0.90) + 1)
    Vx = V[:, ::-1][:, :k]
    Px = np.eye(ta.NV) - Vx @ Vx.T
    r = ta.NV - k
    e, U = np.linalg.eigh(np.cov((Zfit @ Px).T))
    W = U[:, -r:] / np.sqrt(e[-r:])
    Sig = W / np.linalg.norm(W, axis=1, keepdims=True)                # unit signature of sensor j (rows)
    kap = np.linalg.norm(W, axis=1)                                   # whitened size of a unit offset on sensor j
    normal, _ = ta.batch(None, "normal")
    healthy = list(Ahold) + list(normal)
    dt, onset = ta.DT, ta.ONSET
    i0 = int(round(onset / dt))
    res = json.loads((HERE / "tep_attribution.json").read_text())["cases"]
    G = lambda Y: (std(Y) @ W) @ Sig.T                                # directional residuals, all sensors
    paths = lambda g: np.stack([_cusum_path(g[:, j], K) for j in range(ta.NV)], 1)
    hp = [paths(G(Y)) for Y in healthy]
    h0 = np.quantile([P.max(0) for P in hp], 0.95, axis=0)            # per-sensor 95 % quantile of the 48 h maximum
    c = float(np.quantile([np.max(P.max(0) / h0) for P in hp], 0.95))  # common factor: family-wise 5 % per 48 h
    h = c * h0
    rows = []
    for j in range(1, ta.NV + 1):
        Ys, _ = ta.batch(None, f"s{j:02d}")
        firsts, right = [], []
        for Y in Ys:
            P = paths(G(Y[i0:]))
            hit = P > h
            idx = np.flatnonzero(hit.any(1))
            if len(idx):
                firsts.append(idx[0] * dt)
                right.append(bool(hit[idx[0], j - 1]))
            else:
                firsts.append(np.inf)
        a = ta.V * dt * kap[j - 1]                                    # mean increase of g_j per sample
        bnd = bound(a, K, h[j - 1])
        rows.append(dict(sensor=j, h=float(h[j - 1]), median_first=float(np.median(firsts)),
                         bound50=bnd * dt if bnd else None, isolated=float(np.mean(right)) if right else None,
                         pointwise_t50=res[f"sensor{j}"]["t50_res"]))
        print(rows[-1], flush=True)
    print(f"family-wise factor c = {c:.2f}")
    return dict(k=K, r=r, c=c, rows=rows)


def _cusum_path(g, k):
    S, out = 0.0, np.empty(len(g))
    for t, x in enumerate(g):
        S = max(0.0, S + x - k)
        out[t] = S
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    out = dict(synthetic=synthetic(rng), tep=tep())
    (HERE / "sequential.json").write_text(json.dumps(out, indent=1))
