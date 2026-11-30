"""Experiment 1: five detectors x seven noises.
False alarms with a Gaussian-calibrated threshold; delay risk at a matched threshold; trade-off curves; delay tails."""
import numpy as np, pandas as pd, os
from cpdrisk import make_noise, NOISES, DETECTORS, calibrate, alarm_times, arl, delays, metrics, cvar, bootstrap_ci

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(11)
theta, target = 1.0, 500
n_pre, T_pre = 3000, 6000
n_post, T_post = 10000, 2000

gpre = make_noise(rng, "Gaussian", T_pre, n_pre)
h_gauss = {d: calibrate(f(gpre), T_pre, target) for d, f in DETECTORS.items()}
del gpre

rows, curves, dl = [], {}, {}
for k in NOISES:
    pre = make_noise(rng, k, T_pre, n_pre)
    post = make_noise(rng, k, T_post, n_post) + theta
    for d, f in DETECTORS.items():
        pp, qq = f(pre), f(post)
        h = calibrate(pp, T_pre, target)
        tg = alarm_times(pp, h_gauss[d])
        dd = delays(qq, h, T_post)
        row = {"noise": k, "detector": d, "h gauss": h_gauss[d], "ARL2FA at Gaussian h": arl(tg, T_pre),
               "PFA100 at Gaussian h": np.mean(tg <= 100), "h matched": h, "ARL2FA matched": arl(alarm_times(pp, h), T_pre)}
        row.update(metrics(dd, horizon=T_post))
        row.update(bootstrap_ci(dd, B=500, seed=len(rows)))
        rows.append(row)
        dl[f"{k}|{d}"] = dd
        if k in ["Gaussian", "Student-t3", "Impulsive"]:
            lo, hi = calibrate(pp, T_pre, 50), calibrate(pp, T_pre, 3000)
            pts = []
            for hh in np.linspace(lo, hi, 12):
                pts.append((arl(alarm_times(pp, hh), T_pre), cvar(delays(qq, hh, T_post))))
            curves[f"{k}|{d}"] = np.array(pts)
        del pp, qq
    print(k, flush=True)
    del pre, post

pd.DataFrame(rows).to_csv(os.path.join(OUT, "e1_grid.csv"), index=False)
np.savez(os.path.join(OUT, "e1_curves.npz"), **curves)
np.savez(os.path.join(OUT, "e1_delays.npz"), **dl)

# Rockafellar-Uryasev check on Gaussian CUSUM delays
d = dl["Gaussian|CUSUM"]
cs = np.unique(d)
ru = [c + np.mean(np.maximum(d - c, 0)) / 0.05 for c in cs]
pd.DataFrame([{"cvar direct": cvar(d), "RU min": min(ru), "argmin c": cs[int(np.argmin(ru))], "VaR95": np.percentile(d, 95)}]).to_csv(
    os.path.join(OUT, "e1_ru_check.csv"), index=False)
print("done")
