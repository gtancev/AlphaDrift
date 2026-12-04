"""Robustness of the sensor-network case study (part B).

Reruns case_study.py under alternative settings and summarises:
  * calibration window (14 / 21 / 28 days), level nu (0.01 / 0.05 / 0.10),
    detection criterion (3 / 5 / 10 x nu) and the random seed of the learned detectors;
  * 95% bootstrap intervals (over the six target devices) of the mean week-6 alarm rate, held-out and matched
    (oracle) thresholds.
Writes robustness/summary.json and prints LaTeX table rows.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIGS = {
    "base": [],
    "cal14": ["--cal-days", "14"], "cal28": ["--cal-days", "28"],
    "nu01": ["--nu", "0.01"], "nu10": ["--nu", "0.10"],
    "crit3": ["--crit-mult", "3"], "crit10": ["--crit-mult", "10"],
    "seed1": ["--seed", "1"], "seed2": ["--seed", "2"],
    "oracle": ["--oracle"], "oracle_cal28": ["--oracle", "--cal-days", "28"],
}
KEY = ["Single device: Robust covariance", "Single device: One-class SVM", "Single device: LOF",
       "Network: Robust covariance", "Network: Isolation forest", "Network: One-class SVM", "Network: LOF",
       "Network: Autoencoder", "Network: Autoencoder, weighted", "Network: PCA-SPE", "Network: max sensor residual"]
KINDS = ["offset CO", "offset NO2", "gain loss"]


def run(tag):
    if not (HERE / "robustness" / f"case_study_{tag}.json").exists() or "--rerun" in sys.argv:
        subprocess.run([sys.executable, str(HERE / "case_study.py"), "--tag", tag] + CONFIGS[tag], check=True,
                       capture_output=True)
    return tag, json.loads((HERE / "robustness" / f"case_study_{tag}.json").read_text())


with ThreadPoolExecutor(max_workers=3) as ex:
    R = dict(ex.map(run, CONFIGS))


def detected(r, kd, n):
    return int(sum(x is not None for x in r["B"][kd][n]))


summary = {"configs": {t: R[t]["config"] for t in R}, "detected": {}, "week6": {}, "dip": {}, "bootstrap": {}}
for t, r in R.items():
    summary["detected"][t] = {kd: {n: detected(r, kd, n) for n in KEY} for kd in KINDS}
    summary["week6"][t] = {kd: {n: r["B_power"][kd][n]["week6"] for n in KEY} for kd in KINDS}
    summary["dip"][t] = {k: v["devices_with_lower_rate"] for k, v in r["B_dip"].items()}
    summary.setdefault("baseline_rate", {})[t] = {n: v["mean_rate"] for n, v in r["A_summary"]["network"].items()}
    summary["dip_total"] = sum(v["n_devices"] for v in r["B_dip"].values())

rng = np.random.default_rng(0)
for t in ["base", "oracle"]:
    for kd in KINDS:
        for n in KEY:
            v = np.array(R[t]["B_power"][kd][n]["week6_targets"], float)
            v = v[np.isfinite(v)]
            boots = rng.choice(v, (10000, len(v))).mean(1)
            summary["bootstrap"].setdefault(t, {}).setdefault(kd, {})[n] = dict(
                mean=float(v.mean()), lo=float(np.quantile(boots, .025)), hi=float(np.quantile(boots, .975)))
(HERE / "robustness" / "summary.json").write_text(json.dumps(summary, indent=1))

print("dip (devices with lower rate, per single-device detector):")
for t in R:
    print(f"  {t:<13}", summary["dip"][t])
print("\nDetected targets (of 6): offset CO / offset NO2 / gain loss")
for n in KEY:
    print(f"{n:<34}", "  ".join(f"{t}:" + "/".join(str(summary['detected'][t][kd][n]) for kd in KINDS) for t in R))
for t in ["base", "oracle"]:
    print(f"\nBootstrap 95% intervals of mean week-6 alarm rate ({t}):")
    B = summary["bootstrap"][t]
    for n in KEY:
        print(f"{n:<34}", "  ".join(f"{kd}: {B[kd][n]['mean']:.2f} [{B[kd][n]['lo']:.2f}, {B[kd][n]['hi']:.2f}]"
                                    for kd in KINDS))
