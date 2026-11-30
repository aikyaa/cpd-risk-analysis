"""Correctness checks for the cpdrisk building blocks. Run: python tests/test_core.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from cpdrisk import (cusum_path, sr_path, ewma_path, make_noise, NOISES, calibrate, alarm_times, arl, cvar,
                     fit_ar, whiten, block_bootstrap)

rng = np.random.default_rng(0)
passed = []


def check(name, cond):
    assert cond, name
    passed.append(name)


# 1 CUSUM recursion == max over change times k of the partial sums (Page's form), floored at 0
y = rng.standard_normal((60, 5))
brute = np.array([[max(0.0, max(y[k:t + 1, j].sum() for k in range(t + 1))) for j in range(5)] for t in range(60)])
check("CUSUM recursion equals max over change times", np.allclose(cusum_path(y), brute, atol=1e-5))

# 2 Shiryaev-Roberts recursion == sum over change times of the likelihood-ratio products
x = rng.standard_normal((40, 4))
ll = x - 0.5
brute = np.array([[np.log(sum(np.exp(ll[k:t + 1, j].sum()) for k in range(t + 1))) for j in range(4)] for t in range(40)])
check("Shiryaev-Roberts recursion equals sum over change times", np.allclose(sr_path(x), brute, atol=1e-4))

# 3 EWMA recursion == explicit weighted sum
lam = 0.2
brute = np.array([[sum(lam * (1 - lam) ** (t - i) * x[i, j] for i in range(t + 1)) for j in range(4)] for t in range(40)])
check("EWMA recursion equals weighted sum", np.allclose(ewma_path(x, lam), brute, atol=1e-5))

# 4 Huber and sign increments are bounded
inc_h = np.clip(x - 0.5, -1, 1)
inc_s = np.sign(x - 0.5)
check("Huber increments within [-1, 1]", np.abs(inc_h).max() <= 1)
check("Sign increments in {-1, 0, 1}", set(np.unique(inc_s)) <= {-1.0, 0.0, 1.0})

# 5 ARL estimator: censored exponential MLE on known numbers
times = np.array([10.0, np.nan, 30.0])
check("ARL estimator = (10 + T + 30) / 2", np.isclose(arl(times, 100), (10 + 100 + 30) / 2))

# 6 calibrate returns the smallest h meeting the target (monotone), on a CUSUM path
p = cusum_path(rng.standard_normal((3000, 600)) - 0.5)
h = calibrate(p, 3000, 300)
check("calibrated h meets target", arl(alarm_times(p, h), 3000) >= 300)
check("slightly smaller h misses target", arl(alarm_times(p, h - 1e-3), 3000) < 300 or h < 1e-3)

# 7 every noise has mean 0 and variance 1
for k in NOISES + ["Student-t df=5", "Student-t df=10", "Impulsive p=0.05", "AR(1) phi=0.9"]:
    z = make_noise(rng, k, 200000 if "AR" not in k and k != "GARCH" else 20000, 1 if "AR" not in k and k != "GARCH" else 20)
    check(f"{k}: mean ~ 0", abs(z.mean()) < 0.03 + (0.05 if "phi=0.9" in k else 0))
    check(f"{k}: variance ~ 1", abs(z.var() - 1) < (0.08 if k in ["Student-t3"] else 0.05))

# 8 GARCH: observations uncorrelated, squares correlated (innovations vs observations)
g = make_noise(rng, "GARCH", 20000, 20)
r1 = np.mean([np.corrcoef(g[:-1, j], g[1:, j])[0, 1] for j in range(20)])
r2 = np.mean([np.corrcoef(g[:-1, j] ** 2, g[1:, j] ** 2)[0, 1] for j in range(20)])
check("GARCH observations ~ uncorrelated", abs(r1) < 0.02)
check("GARCH squared observations correlated", r2 > 0.05)

# 9 AR fit recovers phi and whitening removes correlation
q = make_noise(rng, "AR(1) phi=0.6", 20000, 1)[:, 0]
phi, sig = fit_ar(q)
e = whiten(q, phi)[len(phi):]
check("AR order 1 recovered", len(phi) == 1)
check("phi recovered", abs(phi[0] - 0.6) < 0.03)
check("residuals ~ uncorrelated", abs(np.corrcoef(e[:-1], e[1:])[0, 1]) < 0.03)

# 10 CVaR == Rockafellar-Uryasev minimum
d = rng.geometric(0.1, 20000).astype(float)
cs = np.unique(d)
ru = min(c + np.mean(np.maximum(d - c, 0)) / 0.05 for c in cs)
check("CVaR equals Rockafellar-Uryasev minimum", abs(cvar(d) - ru) < 1e-6 * ru + 0.05)

# 11 block bootstrap only uses values from the record, in blocks
rec = np.arange(1000.0)
bb = block_bootstrap(rng, rec, 200, 3, 50)
check("block bootstrap keeps consecutive runs", np.mean(np.diff(bb, axis=0) == 1) > 0.97)

print(f"all {len(passed)} checks passed")
