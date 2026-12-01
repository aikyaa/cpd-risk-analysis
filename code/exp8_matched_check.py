"""Experiment 8: are the matched comparisons really at ARL2FA = 500?
Stepwise statistics (Sign-CUSUM) cannot hit 500 exactly. A randomised threshold fixes this:
use the step just below the target with probability p and the step just above otherwise,
with p chosen so the mixed false-alarm rate is exactly 1/500. Same noise and seed as exp1."""
import numpy as np, pandas as pd, os
from cpdrisk import make_noise, NOISES, DETECTORS, calibrate, alarm_times, arl, delays, cvar

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(11)
mix_rng = np.random.default_rng(81)
theta, target = 1.0, 500
n_pre, T_pre = 3000, 6000
n_post, T_post = 10000, 2000

gpre = make_noise(rng, "Gaussian", T_pre, n_pre)
del gpre

rows = []
for k in NOISES:
    pre = make_noise(rng, k, T_pre, n_pre)
    post = make_noise(rng, k, T_post, n_post) + theta
    for d, f in DETECTORS.items():
        pp, qq = f(pre), f(post)
        h_hi = calibrate(pp, T_pre, target)
        arl_hi = arl(alarm_times(pp, h_hi), T_pre)
        d_hi = delays(qq, h_hi, T_post)
        step = 1 if d == "Sign-CUSUM" else 0.02
        h_lo = h_hi - step
        arl_lo = arl(alarm_times(pp, h_lo), T_pre)
        while arl_lo >= target:
            h_lo = h_lo - step
            arl_lo = arl(alarm_times(pp, h_lo), T_pre)
        d_lo = delays(qq, h_lo, T_post)
        if arl_hi <= target * 1.001 or arl_lo >= target:
            p = 0.0
        else:
            p = (1 / target - 1 / arl_hi) / (1 / arl_lo - 1 / arl_hi)
        use_lo = mix_rng.random(n_post) < p
        d_mix = np.where(use_lo, d_lo, d_hi)
        rows.append({"noise": k, "detector": d, "ARL2FA achieved": arl_hi, "CVaR95 at achieved": cvar(d_hi),
                     "ARL2FA step below": arl_lo, "p (step below)": p, "CVaR95 at exactly 500": cvar(d_mix)})
        del pp, qq
    print(k, flush=True)
    del pre, post

t = pd.DataFrame(rows)
t.to_csv(os.path.join(OUT, "e8_matched_check.csv"), index=False)
print(t.round(2).to_string())
