"""Check of the distribution-free initial-dip theorem with non-Gaussian (log-normal) operating conditions.

The condition distribution is taken to be uniform over K atoms drawn from a log-normal law, so the
reference density q0 (a Gaussian mixture) and the Tweedie posterior covariance Cov(eta | y) are exact.
Theory:  dFAR/deps = -(lambda_nu / sigma^2) * E_{Q0}[ tr Cov(eta|Y) 1{Y in A} / q0(Y) ].
Simulation: central finite differences of FAR under uniform gain loss with common random numbers,
plus the alarm-rate curve showing how long the dip lasts under skewed conditions.
"""
import json
import sys
from pathlib import Path

import numpy as np

rng = np.random.default_rng(7)
QUICK = "--quick" in sys.argv
K = 3000 if not QUICK else 1000            # atoms of the condition distribution
M = 200_000 if not QUICK else 40_000       # Monte Carlo samples
NU, SIG = 0.05, 2.0
S = np.array([[0.5, 0.0], [-0.3, -0.5]])   # two sensors, two variables, cross-sensitivity
z = np.array([-20.0, 15.0])
mu, cv = np.array([60.0, 25.0]), np.array([0.8, 0.6])
lsd = np.sqrt(np.log(1 + cv ** 2)); lmu = np.log(mu) - lsd ** 2 / 2
X = np.exp(lmu + lsd * rng.standard_normal((K, 2)))
ETA = X @ S.T + z                           # noise-free signals (atoms)
m = 2


def posterior(Y, chunk=4000):
    """Return q0(Y) and tr Cov(eta | Y) for the exact Gaussian-mixture reference law."""
    q = np.empty(len(Y)); tc = np.empty(len(Y))
    for i in range(0, len(Y), chunk):
        y = Y[i:i + chunk]
        d2 = ((y[:, None, :] - ETA[None, :, :]) ** 2).sum(-1)
        lw = -d2 / (2 * SIG ** 2)
        mx = lw.max(1, keepdims=True)
        w = np.exp(lw - mx)
        s = w.sum(1, keepdims=True)
        q[i:i + chunk] = (s[:, 0] / K) * np.exp(mx[:, 0]) / (2 * np.pi * SIG ** 2) ** (m / 2)
        p = w / s
        mean = p @ ETA
        second = p @ (ETA ** 2)
        tc[i:i + chunk] = (second - mean ** 2).sum(1)
    return q, tc


idx = rng.integers(0, K, M)
U = ETA[idx] - z
E = SIG * rng.standard_normal((M, 2))
Y0 = z + U + E
q, tc = posterior(Y0)
lam = np.quantile(q, NU)                    # ideal level set A = {q0 >= lam}, level nu
inA = q >= lam
slope_theory = -(lam / SIG ** 2) * np.mean(tc * inA / q)

# central finite differences for the slope at 0
fd = {}
for e in [0.005, 0.01]:
    qp, _ = posterior(z + (1 - e) * U + E)
    qm, _ = posterior(z + (1 + e) * U + E)
    fd[e] = float((np.mean(qp < lam) - np.mean(qm < lam)) / (2 * e))
# alarm-rate curve: how long does the dip last?
eps = np.linspace(0, 0.3, 13)
far = [float(np.mean(posterior(z + (1 - e) * U + E)[0] < lam)) for e in eps]
out = dict(lambda_nu=float(lam), slope_theory=float(slope_theory), slope_central_fd=fd,
           eps=eps.tolist(), far=far, K=K, M=M, sigma=SIG)
print(json.dumps(out, indent=1))
json.dump(out, open(Path(__file__).resolve().parent / "check_dip_nongaussian.json", "w"), indent=1)
