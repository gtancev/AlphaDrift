"""Closed-loop Tennessee Eastman simulation: revised plant (Bathelt, Ricker and Jelali, 2015) under the decentralised
multiloop control of Ricker (1996), Mode 1, as in Ricker's Simulink model MultiLoop_mode1.mdl (no override loops).

Controllers (velocity-form discrete PI, as in Ricker's TElib, sampled every TS = 0.0005 h unless stated):
  flow loops    xmv1 D, xmv2 E, xmv3 A, xmv4 C, xmv6 purge, xmv7 separator, xmv8 stripper;
                setpoint = ratio r_i * Fp, measured xmeas 2, 3, 1, 4, 10, 14, 17
  production    Fp = 100 / 22.89 * F_sp + PI(F_sp, xmeas17)
  stripper level   -> r7      separator level -> r6      reactor pressure -> r5 (purge)
  reactor level    -> separator temperature setpoint -> xmv11 (condenser coolant)
  reactor temperature -> xmv10 (reactor coolant)
  %G in product    -> Eadj -> feedforward r2 (D), r3 (E)
  yA, yAC (analysers, every 0.1 h) -> ratio trimming of r1 (A) and r4 (C)
  recycle valve 0 %, steam valve 0 %, agitator 100 %.
A sensor fault adds an offset ramp to one measurement. "inside" the loop it is seen by the controllers and by the
monitor; "outside" only by the monitor (the controllers see the true value).
"""
import numpy as np

from teplant import Plant

TS = 0.0005                       # controller sampling period [h]
SUB = 2                           # plant Euler substeps per controller period

# Mode 1 initial plant state (Ricker, Mode1xInitial.mat, continuous states)
X0 = np.array([
    11.95218, 7.9503, 4.86845, 0.27297, 18.17096, 6.07569, 138.77247, 136.12806, 2.52405, 62.62714, 41.65631, 25.5223,
    0.15169, 10.74616, 3.59337, 52.27908, 41.1175, 0.64882, 0.42479, 0.00788, 0.89337, 0.0096, 0.51507, 0.16682,
    48.18312, 39.42052, 0.38015, 113.68416, 52.61173, 66.66135, 21.21217, 58.94197, 14.33666, 17.6491, 8.51217,
    1.13799, 102.48003, 92.26253, 62.80656, 53.28603, 26.66125, 60.4848, 0.0, 24.23469, 37.2091, 46.43089, 0.0,
    35.94459, 12.20955, 100.0])

SP = dict(prod=22.89, strip_level=50.0, sep_level=50.0, reac_level=65.0, reac_press=2800.0, pctG=53.8,
          yA=100 * 32.2 / (32.2 + 18.8), yAC=32.2 + 18.8, reac_temp=122.9)


class PI:
    """Velocity-form discrete PI with saturated, one-sample-delayed output (Ricker's TElib 'Discrete PI')."""

    def __init__(self, kc, ti, ts, x0, hi=np.inf, lo=-np.inf):
        self.kc, self.a, self.u, self.hi, self.lo, self.e1 = kc, ts / ti, x0, hi, lo, None

    def step(self, sp, meas):
        e = sp - meas
        out = self.u
        de = self.kc * ((1 + self.a) * e - (e if self.e1 is None else self.e1))
        self.e1 = e
        self.u = min(max(self.u + de, self.lo), self.hi)
        return out


class VelPI:
    """Velocity-form PI returning the increment only (Ricker's TElib 'Vel PI')."""

    def __init__(self, kc, ti, ts):
        self.kc, self.a, self.e1 = kc, ts / ti, None

    def step(self, sp, meas):
        e = sp - meas
        d = self.kc * ((1 + self.a) * e - (e if self.e1 is None else self.e1))
        self.e1 = e
        return d


class Controller:
    def __init__(self, y0, sp=SP):
        self.sp = dict(sp)
        x = X0[38:50]
        self.fp = 100.0
        f = lambda j: y0[j - 1] / self.fp                       # initial ratios: measured flow / Fp
        self.r = {1: f(1), 4: f(4), 5: f(10), 6: f(14), 7: f(17)}
        self.eadj = 0.0
        self.r[2], self.r[3] = self.feedforward(self.sp["pctG"], self.eadj)
        flow = lambda kc, x0: PI(kc, 0.001 / 60, TS, x0, 100.0, 0.0)
        self.flows = {1: (flow(1.6e-6, x[0]), 2, 2), 2: (flow(1.8e-6, x[1]), 3, 3), 3: (flow(0.01, x[2]), 1, 1),
                      4: (flow(0.003, x[3]), 4, 4), 6: (flow(0.01, x[5]), 5, 10), 7: (flow(4e-4, x[6]), 6, 14),
                      8: (flow(4e-4, x[7]), 7, 17)}               # xmv -> (PI, ratio index, measured xmeas)
        self.prod = PI(3.2, 120 / 60, TS, 0.0, 30.0, -30.0)
        self.strip = PI(-2e-4, 200 / 60, TS, self.r[7], 100.0, 0.0)
        self.sep = PI(-1e-3, 200 / 60, TS, self.r[6], 100.0, 0.0)
        self.press = PI(-1e-4, 20 / 60, TS, self.r[5], 100.0, 0.0)
        self.rlevel = PI(0.8, 60 / 60, TS, y0[10], 120.0, 0.0)
        self.rtemp = PI(-8.0, 7.5 / 60, TS, x[9], 100.0, 0.0)
        self.stemp = PI(-4.0, 15 / 60, TS, x[10], 100.0, 0.0)
        self.pctG = PI(-0.4, 100 / 60, TS, 0.0)
        self.yA, self.yAC = VelPI(2e-4, 1.0, 0.1), VelPI(3e-4, 2.0, 0.1)
        self.sp_prod_rl, self.sp_G_rl = self.sp["prod"], self.sp["pctG"]
        self.xmv = x.copy()
        self.k = 0

    @staticmethod
    def feedforward(g, eadj, fp=100.0):
        r2 = np.polyval([1.5192e-3, 5.9446e-1, 2.7690e-1], g) - 32 * eadj / fp
        r3 = np.polyval([-1.1377e-3, -8.0893e-1, 9.1060e1], g) + 46 * eadj / fp
        return r2, r3

    def step(self, y):
        """One controller period; y = xmeas (41) as seen by the controllers. Returns xmv (12)."""
        sp = self.sp
        # rate-limited setpoints (production 0.3*22.95/24 per h, %G 50/24 per h)
        lim = 0.3 * 22.95 / 24 * TS
        self.sp_prod_rl += np.clip(sp["prod"] - self.sp_prod_rl, -lim, lim)
        lim = 50 / 24 * TS
        self.sp_G_rl += np.clip(sp["pctG"] - self.sp_G_rl, -lim, lim)
        self.fp = 100 / 22.89 * self.sp_prod_rl + self.prod.step(self.sp_prod_rl, y[16])
        self.r[7] = self.strip.step(sp["strip_level"], y[14])
        self.r[6] = self.sep.step(sp["sep_level"], y[11])
        self.r[5] = self.press.step(sp["reac_press"], y[6])
        sep_temp_sp = self.rlevel.step(sp["reac_level"], y[7])
        self.xmv[9] = self.rtemp.step(sp["reac_temp"], y[8])
        self.xmv[10] = self.stemp.step(sep_temp_sp, y[10])
        self.eadj = self.pctG.step(self.sp_G_rl, y[39])
        self.r[2], self.r[3] = self.feedforward(self.sp_G_rl, self.eadj, self.fp)
        if self.k % 200 == 0:                                     # analyser loops every 0.1 h
            a, c = y[22], y[24]
            d14 = self.yA.step(sp["yA"], 100 * a / (a + c))
            d15 = self.yAC.step(sp["yAC"], a + c)
            self.r[1] += d14
            self.r[4] += -d14 + d15
        for j, (pi, ri, mj) in self.flows.items():
            self.xmv[j - 1] = pi.step(self.r[ri] * self.fp, y[mj - 1])
        self.xmv[4], self.xmv[8], self.xmv[11] = 0.0, 0.0, 100.0
        self.k += 1
        return self.xmv


def simulate(hours, seed, burn_in=24.0, dt_save=0.05, idv=None, fault=None, idv_after=None):
    """Run burn_in + hours; return (t, Y) with Y the measurements seen by the monitor, sampled every dt_save hours
    after the burn-in. idv: 28 disturbance flags (default: IDV8, random feed composition, as in Ricker's model).
    fault: dict(j=xmeas index 1..41, v=offset per hour, onset=hours after burn-in, inside=bool).
    idv_after: (onset, flags) switches the disturbance flags to `flags` at `onset` hours after the burn-in."""
    p = Plant(seed=seed)
    p.x = X0.copy()
    d = np.zeros(28)
    if idv is None:
        d[7] = 1.0
    else:
        d[:] = idv
    y, _ = p.output(0.0, X0[38:50].copy(), d)
    c = Controller(y)
    n_tot = int(round((burn_in + hours) / TS))
    every = int(round(dt_save / TS))
    n_burn = int(round(burn_in / TS))
    out_t, out_y = [], []
    t = 0.0
    xmv = c.xmv.copy()
    h = TS / SUB
    for k in range(n_tot):
        y, code = p.output(t, xmv, d)
        if code:
            raise RuntimeError(f"plant shutdown (code {code}) at t = {t:.2f} h")
        ym = y.copy()
        tt = t - burn_in
        if idv_after is not None and tt > idv_after[0]:
            d = np.asarray(idv_after[1], dtype=float)
        if fault is not None and tt > fault["onset"]:
            ym[fault["j"] - 1] += fault["v"] * (tt - fault["onset"])
        xmv = c.step(ym if (fault is not None and fault.get("inside", True)) else y).copy()
        if k >= n_burn and (k - n_burn) % every == 0:
            out_t.append(tt)
            out_y.append(ym)
        for _ in range(SUB):
            p.x = p.x + h * p.deriv(t, p.x, xmv, d)
            t += h
    return np.array(out_t), np.array(out_y)
