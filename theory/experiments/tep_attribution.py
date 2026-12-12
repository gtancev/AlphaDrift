"""Attribution test (Proposition "Attribution"): sensor drift versus equipment degradation in the closed-loop Tennessee
Eastman process (revised plant, Ricker's decentralised Mode 1 control; tep_closed/tesim.py, built by tep_closed/build.sh).

Equipment degradation is IDV13, the slow drift of the reaction kinetics; sensor degradation is an offset ramp on one
measurement, seen only by the monitor (outside the loops), so that the sensor fault does not move the process.

Protocol
  * Condition space V_x: N_CAL normal runs (IDV8, random feed composition), 48 h after a 12 h burn-in, xmeas 1-22,
    standardised by their mean and sd; 90 %-variance PCA as in certify.py. Residual test A_res on V_x-perp, whitened,
    threshold at the held-out 95 % quantile.
  * Equipment space V_q: N_CAL further runs with IDV8 and IDV13 (kinetics varying over the run), i.e. reference data that
    span health states of the equipment. Their residual off V_x is reduced by PCA to the directions explaining EQ_VAR of
    its variance in excess of the noise; V_q = V_x + these directions. Sensor test A_s on V_q-perp, whitened with the
    normal runs, threshold at the held-out 95 % quantile of normal and IDV13 runs together.
  * Test cases (R runs each, onset ONSET h after the burn-in, horizon HOURS):
      normal          IDV8 only
      equipment       IDV13 switched on at the onset
      sensor j        offset ramp of V calibration sd per hour on xmeas j (j = 1..22)
      sensor j + eq.  both at once
  * Prediction: A_s keeps its level under equipment degradation; A_res does not. For sensor drift, the attribution time
    of A_s is sqrt(lambda*(c_s, r_s)) / (V kappa_s,j), the certificate with the sensor redundancy r_s.
  * Isolation (Proposition, part iv): at every alarm of A_s, the whitened sensor residual w is compared with the
    signatures s_j = W^T e_j of single-sensor offsets; the alarm points to argmax_j cos^2(w, s_j). An alarm whose best
    alignment is below a cutoff (5 % quantile over sensor-fault alarms of the first half of the seeds) has no
    single-sensor signature and is reported as "unexplained": neither modelled equipment nor one sensor.
  * Unmodelled equipment degradation: IDV14 and IDV15 (sticking reactor / condenser cooling-water valves), switched on
    at the onset; neither is represented in the reference data that define V_q.
Writes tep_attribution.json; runs are cached in tep_closed/cache/.
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tep_closed"))
sys.path.insert(0, str(HERE))
from certify import lam_star, residual_test  # noqa: E402
from tesim import simulate  # noqa: E402

CACHE = HERE / "tep_closed" / "cache"
NU, V, ONSET, HOURS, BURN, DT = 0.05, 0.2, 4.0, 44.0, 12.0, 0.05
N_CAL, R, EQ_VAR = 24, 20, 0.95
SEED0 = 2000003
NV = 22
IDV8 = np.zeros(28)
IDV8[7] = 1.0
IDV8_13 = IDV8.copy()
IDV8_13[12] = 1.0


def run(args):
    seed, hours, fault, idv, idv_after = args
    try:
        t, Y = simulate(hours, seed=seed, burn_in=BURN, dt_save=DT, fault=fault, idv=idv, idv_after=idv_after)
        return Y[:, :NV], ""
    except RuntimeError as e:
        return None, str(e)


def batch(jobs, name):
    f = CACHE / f"attr_{name}.npz"
    if f.exists() or jobs is None:
        z = np.load(f)
        return z["Y"], z["err"]
    with Pool(int(os.environ.get("NPROC", os.cpu_count()))) as p:
        res = p.map(run, jobs)
    n = int(round(jobs[0][1] / DT))
    Y = np.array([r[0] if r[0] is not None else np.full((n, NV), np.nan) for r in res])
    err = np.array([r[1] for r in res])
    np.savez_compressed(f, Y=Y, err=err)
    return Y, err


def whitened(Zfit, P, r):
    """Statistic ||W^T z||^2 on range(P), whitened with the covariance of the projected fitting data."""
    e, U = np.linalg.eigh(np.cov((Zfit @ P).T))
    W = U[:, -r:] / np.sqrt(e[-r:])
    return (lambda Z: ((Z @ W) ** 2).sum(1)), np.linalg.norm(W, axis=1), W


def main():
    CACHE.mkdir(exist_ok=True)
    nfit = N_CAL * 2 // 3
    calA, _ = batch([(SEED0 + 2 * i, 48.0, None, IDV8, None) for i in range(N_CAL)], "cal_normal")
    calB, errB = batch([(SEED0 + 500 + 2 * i, 48.0, None, IDV8_13, None) for i in range(N_CAL)], "cal_equipment")
    okB = ~np.isnan(calB[:, 0, 0])
    Afit, Ahold = np.concatenate(calA[:nfit]), np.concatenate(calA[nfit:])
    Bruns = calB[okB]
    nb = len(Bruns) * 2 // 3
    Bfit, Bhold = np.concatenate(Bruns[:nb]), np.concatenate(Bruns[nb:])
    mu, sd = Afit.mean(0), Afit.std(0)
    std = lambda Y: (Y - mu) / sd

    # condition space and residual test
    T_res, kappa, r, k = residual_test(std(Afit))
    c_res = float(np.quantile(T_res(std(Ahold)), 1 - NU))
    ev, Vx = np.linalg.eigh(np.cov(std(Afit).T))
    Vx = Vx[:, ::-1][:, :k]
    Px = np.eye(NV) - Vx @ Vx.T

    # equipment directions: residual variance of the IDV13 runs off V_x in excess of the noise
    noise = np.linalg.eigvalsh(np.cov((std(Afit) @ Px).T))[-1]
    eb, Ub = np.linalg.eigh(np.cov((std(Bfit) @ Px).T))
    eb, Ub = eb[::-1], Ub[:, ::-1]
    excess = np.clip(eb - noise, 0, None)
    ke = int(np.searchsorted(np.cumsum(excess) / excess.sum(), EQ_VAR) + 1)
    Q, _ = np.linalg.qr(np.hstack([Vx, Ub[:, :ke]]))
    Ps = np.eye(NV) - Q @ Q.T
    rs = NV - Q.shape[1]
    T_s, kappa_s, Ws = whitened(std(Afit), Ps, rs)
    Sig = Ws / np.linalg.norm(Ws, axis=1, keepdims=True)          # row j: unit signature of an offset on sensor j
    c_s = float(np.quantile(T_s(std(np.concatenate([Ahold, Bhold]))), 1 - NU))
    cert_res = np.sqrt(lam_star(c_res, r)) / (V * kappa)
    cert_s = np.sqrt(lam_star(c_s, rs)) / (V * kappa_s)
    print(f"k = {k}, r = {r}, equipment directions = {ke}, r_s = {rs}, IDV13 calibration runs ok {okB.sum()}/{N_CAL}",
          flush=True)

    seeds = [SEED0 + 5000 + 2 * i for i in range(R)]
    n = int(round((HOURS + ONSET) / DT))
    tgrid = np.arange(n) * DT - ONSET
    post, pre = tgrid > 0.5, (tgrid > -ONSET + 0.5) & (tgrid <= 0)

    def alarms(Ys, T, c):
        ok = ~np.isnan(Ys[:, :, 0])
        A = np.ones(ok.shape)                                     # after a shutdown: alarmed
        A[ok] = T(std(Ys[ok])) > c
        return A

    def t50(A):
        f = np.convolve(A.mean(0), np.ones(20) / 20, mode="same")
        i = np.flatnonzero((f >= 0.5) & post)
        return float(tgrid[i[0]]) if len(i) else None

    out = dict(k=k, r=r, k_equipment=ke, r_s=rs, V=V, onset=ONSET, horizon=HOURS, runs=R, n_cal=N_CAL,
               c_res=c_res, c_s=c_s, kappa=kappa.tolist(), kappa_s=kappa_s.tolist(), cert_res=cert_res.tolist(),
               cert_s=cert_s.tolist(), cases={})

    def record(key, Ys, err):
        Ar, As = alarms(Ys, T_res, c_res), alarms(Ys, T_s, c_s)
        cs = dict(shutdowns=int(sum(bool(e) for e in err)), t50_res=t50(Ar), t50_s=t50(As),
                  level_pre_res=float(Ar[:, pre].mean()), level_pre_s=float(As[:, pre].mean()),
                  rate_post_res=float(Ar[:, post].mean()), rate_post_s=float(As[:, post].mean()),
                  rate_last12_res=float(Ar[:, tgrid > HOURS - 12].mean()),
                  rate_last12_s=float(As[:, tgrid > HOURS - 12].mean()))
        out["cases"][key] = cs
        print(f"{key:14s} res t50 {cs['t50_res']}  s t50 {cs['t50_s']}  post rate res {cs['rate_post_res']:.3f} "
              f"s {cs['rate_post_s']:.3f}  shutdowns {cs['shutdowns']}", flush=True)

    def align(Ys):
        """For each sample: best single-sensor alignment cos^2 and the sensor it points to (NaN after a shutdown)."""
        ok = ~np.isnan(Ys[:, :, 0])
        cos2, arg = np.full(ok.shape, np.nan), np.full(ok.shape, -1)
        w = std(Ys[ok]) @ Ws
        c = (w @ Sig.T) ** 2 / (w ** 2).sum(1, keepdims=True)
        cos2[ok], arg[ok] = c.max(1), c.argmax(1) + 1
        return cos2, arg

    eq = (ONSET, IDV8_13)
    iso = {}
    record("normal", *batch([(s, HOURS + ONSET, None, IDV8, None) for s in seeds], "normal"))
    record("equipment", *batch([(s, HOURS + ONSET, None, IDV8, eq) for s in seeds], "equipment"))
    for j in range(1, NV + 1):
        fault = dict(j=j, v=V * sd[j - 1], onset=ONSET, inside=False)
        record(f"sensor{j}", *batch([(s, HOURS + ONSET, fault, IDV8, None) for s in seeds], f"s{j:02d}"))
        record(f"sensor{j}+eq", *batch([(s, HOURS + ONSET, fault, IDV8, eq) for s in seeds], f"s{j:02d}_eq"))
        for key, name in ((f"sensor{j}", f"s{j:02d}"), (f"sensor{j}+eq", f"s{j:02d}_eq")):
            Ys, _ = batch(None, name)
            iso[key] = (Ys, j)

    # isolation: cutoff from sensor-fault alarms of the first half of the seeds, evaluated on the second half
    half = R // 2
    def alarmed_align(Ys, rows):
        As = alarms(Ys[rows], T_s, c_s).astype(bool) & post[None, :]
        cos2, arg = align(Ys[rows])
        return cos2[As & ~np.isnan(cos2)], arg[As & ~np.isnan(cos2)]
    cut = float(np.quantile(np.concatenate([alarmed_align(Ys, slice(0, half))[0]
                                            for k, (Ys, j) in iso.items() if "+" not in k]), 0.05))
    res_iso = {}
    for k, (Ys, j) in iso.items():
        c2, a = alarmed_align(Ys, slice(half, R))
        res_iso[k] = dict(alarms=int(len(c2)), correct=float(np.mean(a == j)) if len(c2) else None,
                          unexplained=float(np.mean(c2 < cut)) if len(c2) else None)
    out["isolation"] = dict(cutoff=cut, cases=res_iso)
    print(f"isolation cutoff cos2 = {cut:.3f}", flush=True)

    # unmodelled equipment degradation, and the modelled one for comparison
    for idv in (13, 14, 15):
        flags = IDV8.copy()
        flags[idv - 1] = 1.0
        key = "equipment" if idv == 13 else f"unmodelled_idv{idv}"
        if idv != 13:
            record(key, *batch([(s, HOURS + ONSET, None, IDV8, (ONSET, flags)) for s in seeds], f"idv{idv}"))
        Ys, _ = batch(None, "equipment" if idv == 13 else f"idv{idv}")
        c2, a = alarmed_align(Ys, slice(0, R))
        out["cases"][key].update(s_alarms=int(len(c2)), unexplained=float(np.mean(c2 < cut)) if len(c2) else None,
                                 top_sensor=int(np.bincount(a).argmax()) if len(c2) else None,
                                 top_sensor_share=float(np.bincount(a).max() / len(a)) if len(c2) else None)
        print(key, {q: out["cases"][key][q] for q in ("rate_post_res", "rate_post_s", "unexplained", "top_sensor",
                                                       "top_sensor_share")}, flush=True)
    (HERE / "tep_attribution.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
