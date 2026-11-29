"""Experiment 6: severity sensitivity for all five detectors.
Tail heaviness (Student-t df = 3, 5, 10, Gaussian), correlation (AR(1) phi = 0, 0.3, 0.6, 0.9) and
outlier rate (impulsive p = 0, 1%, 2%, 5%). Gaussian-calibrated false alarms and matched delay risk with CIs."""
import numpy as np, pandas as pd, os
from cpdrisk import make_noise, DETECTORS, calibrate, alarm_times, arl, delays, metrics, bootstrap_ci

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(61)
theta, target = 1.0, 500
n_pre, T_pre, n_post, T_post = 2000, 6000, 5000, 2000

families = {
    "tails": [("Student-t df=3", 3), ("Student-t df=5", 5), ("Student-t df=10", 10), ("Gaussian", np.inf)],
    "correlation": [("Gaussian", 0.0), ("AR(1) phi=0.3", 0.3), ("AR(1) phi=0.6", 0.6), ("AR(1) phi=0.9", 0.9)],
    "outliers": [("Gaussian", 0.0), ("Impulsive p=0.01", 0.01), ("Impulsive p=0.02", 0.02), ("Impulsive p=0.05", 0.05)],
}
gpre = make_noise(rng, "Gaussian", T_pre, n_pre)
h_gauss = {d: calibrate(f(gpre), T_pre, target) for d, f in DETECTORS.items()}
del gpre

rows = []
for fam, items in families.items():
    for kind, level in items:
        pre = make_noise(rng, kind, T_pre, n_pre)
        post = make_noise(rng, kind, T_post, n_post) + theta
        for d, f in DETECTORS.items():
            pp, qq = f(pre), f(post)
            h = calibrate(pp, T_pre, target)
            dd = delays(qq, h, T_post)
            row = {"family": fam, "noise": kind, "level": level, "detector": d,
                   "ARL2FA at Gaussian h": arl(alarm_times(pp, h_gauss[d]), T_pre), "h matched": h,
                   "ARL2FA matched": arl(alarm_times(pp, h), T_pre)}
            row.update(metrics(dd, horizon=T_post))
            row.update(bootstrap_ci(dd, B=400, seed=len(rows)))
            rows.append(row)
            del pp, qq
        print(fam, kind, flush=True)
        del pre, post
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e6_sensitivity.csv"), index=False)
print("done")
