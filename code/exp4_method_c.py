"""Experiment 4: Method C. Choose one of seven configurations of the five detectors (CUSUM, SR, EWMA,
Huber-CUSUM with c = 0.5, 1, 2, Sign-CUSUM) and its threshold from one quiet record by estimated CVaR95;
evaluate the chosen design on fresh data against the best possible candidate."""
import numpy as np, pandas as pd, os
from cpdrisk import make_noise, NOISES, calibrate, alarm_times, arl, delays, cvar, iid_candidates, design_from_record

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(31)
theta, target, deadline = 1.0, 500, 30
T_ref, n_ref, T_post, n_post, burn = 6000, 1500, 2000, 4000, 8
records, n_q = 10, 10000
cands = iid_candidates(theta)

rows = []
for k in NOISES:
    designs = []
    for r in range(records):
        q = make_noise(rng, k, n_q, 1)[:, 0]
        for d in design_from_record(rng, q, target, theta, use_ar=False):
            d["record"] = r
            designs.append(d)
    pre = make_noise(rng, k, T_ref + burn, n_ref)
    x = make_noise(rng, k, T_post + burn, n_post); x[burn:] += theta
    pre_raw, post_raw = pre[burn:], x[burn:]
    oracle = {}
    for name, det in cands.items():
        pp, qq = det(pre_raw), det(post_raw)
        oracle[name] = cvar(delays(qq, calibrate(pp, T_ref, target), T_post))
        for d in designs:
            if d["detector"] == name:
                dd = delays(qq, d["h"], T_post)
                d.update({"true CVaR95": cvar(dd), "true P(D>30)": np.mean(dd > deadline), "true ARL2FA": arl(alarm_times(pp, d["h"]), T_ref), "censored": np.mean(dd >= T_post)})
        del pp, qq
    best = min(oracle.values())
    for d in designs:
        rows.append({"noise": k, "record": d["record"], "detector": d["detector"], "h": d["h"], "est CVaR95": d["est CVaR95"],
                     "est P(D>30)": d["est P(D>30)"], "true CVaR95": d["true CVaR95"], "true P(D>30)": d["true P(D>30)"],
                     "true ARL2FA": d["true ARL2FA"], "censored": d["censored"], "best possible CVaR95": best,
                     "best possible detector": min(oracle, key=oracle.get),
                     **{f"oracle {n}": v for n, v in oracle.items()}})
    print(k, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e4_method_c.csv"), index=False)
print("done")
