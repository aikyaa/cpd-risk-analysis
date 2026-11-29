"""SUPPLEMENTARY (not part of the report/slides).
Experiment 3: correlated noise. Is the failure under AR noise a detector problem or a threshold problem?
For AR(1) with phi in {0.3, 0.6, 0.9}: plain CUSUM vs AR-whitened CUSUM, each with a Gaussian-model threshold
(Algorithm A) or a threshold learned from a quiet record (Algorithm B)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from cpdrisk import (make_noise, cusum_path, fit_ar, whiten, ar_detectors, calibrate, alarm_times, arl, delays,
                     cvar, block_bootstrap)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "supplementary")
rng = np.random.default_rng(41)
theta, target = 1.0, 500
T_ref, n_ref, T_post, n_post, burn = 6000, 1500, 1500, 4000, 8
records, n_q = 10, 10000
T_sim, n_sim = 2000, 500
cus = lambda x: cusum_path(x - theta / 2)

h_gauss_cusum = calibrate(cus(rng.standard_normal((T_ref, n_ref))), T_ref, target)
rows = []
for phi in [0.3, 0.6, 0.9]:
    k = f"AR(1) phi={phi}"
    pre = make_noise(rng, k, T_ref + burn, n_ref)
    x = make_noise(rng, k, T_post + burn, n_post); x[burn:] += theta
    pre_raw, post_raw = pre[burn:], x[burn:]
    pc, qc = cus(pre_raw), cus(post_raw)
    h_or = calibrate(pc, T_ref, target)
    oracle_cusum = cvar(delays(qc, h_or, T_post))
    # oracle AR-CUSUM with the true coefficient
    d0, dets0 = ar_detectors(np.array([phi]), np.sqrt(1 - phi ** 2), theta)
    zp0 = whiten(pre, np.array([phi]))[burn:] / np.sqrt(1 - phi ** 2)
    zq0 = whiten(x, np.array([phi]))[burn:] / np.sqrt(1 - phi ** 2)
    pa = dets0["AR-CUSUM"](zp0)
    oracle_ar = cvar(delays(dets0["AR-CUSUM"](zq0), calibrate(pa, T_ref, target), T_post))
    del pa, zp0, zq0
    for r in range(records):
        q = make_noise(rng, k, n_q, 1)[:, 0]
        res = {}
        # plain CUSUM
        hA = h_gauss_cusum
        hB = calibrate(cus(block_bootstrap(rng, q, T_sim, n_sim, 50)), T_sim, target)
        for lab, h in [("CUSUM, Gaussian-model h", hA), ("CUSUM, learned h", hB)]:
            res[lab] = (arl(alarm_times(pc, h), T_ref), cvar(delays(qc, h, T_post)))
        # AR-whitened CUSUM with coefficients fitted on the record
        ph, sg = fit_ar(q)
        delta, dets = ar_detectors(ph, sg, theta)
        f = dets["AR-CUSUM"]
        hA2 = calibrate(f(rng.standard_normal((T_sim, n_sim))), T_sim, target)
        z = whiten(q - q.mean(), ph)[len(ph):] / sg
        hB2 = calibrate(f(block_bootstrap(rng, z, T_sim, n_sim, 50)), T_sim, target)
        zp = whiten(pre - q.mean(), ph)[burn:] / sg
        zq = whiten(x - q.mean(), ph)[burn:] / sg
        fp, fq = f(zp), f(zq)
        for lab, h in [("AR-CUSUM, Gaussian-model h", hA2), ("AR-CUSUM, learned h", hB2)]:
            res[lab] = (arl(alarm_times(fp, h), T_ref), cvar(delays(fq, h, T_post)))
        for lab, (a, c) in res.items():
            rows.append({"phi": phi, "record": r, "method": lab, "true ARL2FA": a, "true CVaR95": c,
                         "phi_hat": float(ph[0]) if len(ph) else 0.0, "order": len(ph),
                         "oracle CVaR CUSUM": oracle_cusum, "oracle CVaR AR-CUSUM": oracle_ar,
                         "KL per sample": (theta * (1 - phi)) ** 2 / (2 * (1 - phi ** 2))})
    print(phi, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e3_correlation.csv"), index=False)
print("done")
