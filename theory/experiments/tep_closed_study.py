"""Closed-loop test of Theorem 6 (feedback): sensor drift inside versus outside the control loops of the Tennessee
Eastman process (revised plant, Ricker's decentralised Mode 1 control; tep_closed/tesim.py, built by tep_closed/build.sh).

Protocol
  * Calibration: N_CAL normal runs of 48 h (IDV8 random feed composition, as in Ricker's model) after a 12 h burn-in,
    sampled every 0.05 h; xmeas 1-22. Residual test as in certify.py (90 %-variance PCA, whitened residual), fitted on
    the first two-thirds of the runs, threshold at the 95 % quantile of the held-out third. Per-variable limit on the
    drifting signal: two-sided, at the held-out 95 % quantile of |z_j|.
  * Faults: offset ramp of V calibration sd per hour on xmeas j (j = 1..22), onset 4 h after the burn-in, R runs each,
    the same seeds for every case. "inside": the controllers see the drifting reading; "outside": only the monitor.
  * Certified time (Theorem 6(ii)): t_j = sqrt(lambda*(c, r)) / (V kappa_j), the same for inside and outside: the
    controller can move the process along the manifold but not the off-manifold displacement of the offset.
  * Observed t50: first time the alarm fraction across runs (1 h moving average) reaches 0.5.
Writes tep_closed.json; per-case statistics are cached in tep_closed/cache/.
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
N_CAL, N_NORM, R = 24, 8, 20
SEED0 = 1000003
NV = 22


def run(args):
    seed, hours, fault = args
    try:
        t, Y = simulate(hours, seed=seed, burn_in=BURN, dt_save=DT, fault=fault)
        return t, Y[:, :NV], None
    except RuntimeError as e:
        return None, None, str(e)


def batch(jobs, name):
    f = CACHE / f"{name}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return list(z["Y"]), list(z["err"])
    with Pool(int(os.environ.get("NPROC", os.cpu_count()))) as p:
        res = p.map(run, jobs)
    n = int(round(jobs[0][1] / DT))
    Y = [r[1] if r[1] is not None else np.full((n, NV), np.nan) for r in res]
    err = [r[2] or "" for r in res]
    np.savez_compressed(f, Y=np.array(Y), err=np.array(err))
    return Y, err


def main():
    CACHE.mkdir(exist_ok=True)
    cal, _ = batch([(SEED0 + 2 * i, 48.0, None) for i in range(N_CAL)], "calibration")
    nfit = N_CAL * 2 // 3
    Yfit, Yhold = np.concatenate(cal[:nfit]), np.concatenate(cal[nfit:])
    mu, sd = Yfit.mean(0), Yfit.std(0)
    std = lambda Y: (Y - mu) / sd
    T, kappa, r, k = residual_test(std(Yfit))
    c = float(np.quantile(T(std(Yhold)), 1 - NU))
    zlim = np.quantile(np.abs(std(Yhold)), 1 - NU, axis=0)
    cert = np.sqrt(lam_star(c, r)) / (V * kappa)
    print(f"r = {r}, k = {k}, threshold / chi2 = {c / stats.chi2.isf(NU, r):.2f}", flush=True)

    norm, _ = batch([(SEED0 + 1000 + 2 * i, HOURS + ONSET, None) for i in range(N_NORM)], "normal")
    Zn = std(np.concatenate(norm))
    level = float((T(Zn) > c).mean())
    level_var = ((np.abs(Zn) > zlim).mean(0)).tolist()

    seeds = [SEED0 + 5000 + 2 * i for i in range(R)]
    out = dict(r=r, k=k, V=V, onset=ONSET, horizon=HOURS, runs=R, n_cal=N_CAL, threshold=c,
               thr_over_chi2=c / stats.chi2.isf(NU, r), level=level, level_per_variable=level_var,
               kappa=kappa.tolist(), cert=cert.tolist(), sd=sd.tolist(), cases={})
    for j in range(1, NV + 1):
        for inside in (True, False):
            fault = dict(j=j, v=V * sd[j - 1], onset=ONSET, inside=inside)
            Ys, err = batch([(s, HOURS + ONSET, fault) for s in seeds], f"j{j:02d}_{'in' if inside else 'out'}")
            Ys = np.array(Ys)
            tgrid = np.arange(Ys.shape[1]) * DT - ONSET
            ok = ~np.isnan(Ys[:, :, 0])
            A = np.zeros(ok.shape)
            A[ok] = T(std(Ys[ok])) > c
            A[~ok] = 1.0                                         # after a shutdown: alarmed
            B = np.zeros(ok.shape)
            B[ok] = np.abs(std(Ys[ok])[:, j - 1]) > zlim[j - 1]
            B[~ok] = 1.0

            def t50(Aa):
                f = np.convolve(Aa.mean(0), np.ones(20) / 20, mode="same")
                i = np.flatnonzero((f >= 0.5) & (tgrid > 0.5))
                return float(tgrid[i[0]]) if len(i) else None

            key = f"{j}_{'in' if inside else 'out'}"
            out["cases"][key] = dict(j=j, inside=inside, t50_residual=t50(A), t50_variable=t50(B),
                                     shutdowns=int(sum(bool(e) for e in err)),
                                     level_pre=float(A[:, (tgrid > -ONSET + 0.5) & (tgrid <= 0)].mean()))
            cs = out["cases"][key]
            print(f"xmeas{j:2d} {'inside ' if inside else 'outside'} cert {cert[j - 1]:6.1f}  residual "
                  f"{cs['t50_residual']}  variable {cs['t50_variable']}  shutdowns {cs['shutdowns']}", flush=True)
    (HERE / "tep_closed.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
