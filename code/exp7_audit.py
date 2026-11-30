"""Experiment 7: technical audit.
(a) ARL2FA estimator: censored exponential MLE vs Kaplan-Meier restricted mean vs the true mean from long runs.
(b) Why the bootstrap bound undercovers: bootstrap spread and centre vs the true sampling spread of h.
(c) Delay vs information per sample under AR(1) correlation."""
import numpy as np, pandas as pd, os
from cpdrisk import make_noise, DETECTORS, calibrate, alarm_times, arl

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(71)
target = 500


def km_restricted_mean(times, T):
    """Kaplan-Meier estimate of E[min(tau, T)] (no distributional assumption)."""
    t = np.where(np.isnan(times), T, times)
    event = ~np.isnan(times)
    order = np.argsort(t)
    t, event = t[order], event[order]
    n = len(t)
    surv, area, prev = 1.0, 0.0, 0.0
    at_risk = n
    for ti, ei in zip(t, event):
        area += surv * (ti - prev)
        prev = ti
        if ei:
            surv *= 1 - 1 / at_risk
        at_risk -= 1
    return area + surv * (T - prev)


# (a) estimator audit
rows = []
for k in ["Gaussian", "Student-t3", "Impulsive", "AR(1)", "GARCH"]:
    x = make_noise(rng, k, 30000, 1000)
    for d in ["CUSUM", "Huber-CUSUM", "Shiryaev-Roberts"]:
        p = DETECTORS[d](x)
        h = calibrate(p[:6000], 6000, target)
        full = alarm_times(p, h)
        true_mean = np.nanmean(full) if np.isnan(full).mean() == 0 else arl(full, 30000)
        for T in [2000, 6000]:
            tt = full.copy(); tt[tt > T] = np.nan
            rows.append({"noise": k, "detector": d, "T": T, "censored share": np.isnan(tt).mean(),
                         "true mean (30k runs)": true_mean, "censored exp. MLE": arl(tt, T),
                         "KM restricted mean": km_restricted_mean(tt, T),
                         "P(tau<=50) observed": np.mean(full <= 50), "P(tau<=50) exponential": 1 - np.exp(-50 / true_mean)})
        del p
    del x
    print(k, flush=True)
a = pd.DataFrame(rows)
a["MLE bias %"] = 100 * (a["censored exp. MLE"] / a["true mean (30k runs)"] - 1)
a["KM bias %"] = 100 * (a["KM restricted mean"] / a["true mean (30k runs)"] - 1)
a.to_csv(os.path.join(OUT, "e7_arl_estimator.csv"), index=False)

# (b) bootstrap coverage diagnosis
b = pd.read_csv(os.path.join(OUT, "e2_bound.csv"))
g = pd.read_csv(os.path.join(OUT, "e1_grid.csv"))
h_true = g[g.detector == "CUSUM"].set_index("noise")["h matched"]
rows = []
for (k, n), q in b.groupby(["noise", "length"]):
    boot_sd = (q["width"] / (2 * 1.2816)).median()
    centre = (q["h90"] + (q["h90"] - q["width"])) / 2
    rows.append({"noise": k, "length": n, "true SD of h_hat": q["h_hat"].std(), "bootstrap SD (median)": boot_sd,
                 "SD ratio boot/true": boot_sd / q["h_hat"].std(),
                 "bootstrap centre - h_hat (median)": (centre - q["h_hat"]).median(),
                 "h_hat - true h (median)": (q["h_hat"] - h_true[k]).median(),
                 "coverage of 95% bound": np.mean(q["ARL h95"] >= target)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e7_bootstrap_diagnosis.csv"), index=False)

# (c) delay vs information under AR(1)
s = pd.read_csv(os.path.join(OUT, "e6_sensitivity.csv"))
rows = []
for phi, k in [(0.0, "Gaussian"), (0.3, "AR(1) phi=0.3"), (0.6, "AR(1) phi=0.6"), (0.9, "AR(1) phi=0.9")]:
    q = s[(s.family == "correlation") & (s.noise == k)].set_index("detector")
    info = (1 - phi) ** 2 / (2 * (1 - phi ** 2))
    rows.append({"phi": phi, "KL per sample I": info, "log(500)/I": np.log(500) / info,
                 "best ADD": q["ADD"].min(), "CUSUM ADD": q.loc["CUSUM", "ADD"], "spread across detectors %": 100 * (q["ADD"].max() / q["ADD"].min() - 1)})
c = pd.DataFrame(rows)
c["ADD ratio to phi=0"] = c["best ADD"] / c["best ADD"].iloc[0]
c["1/I ratio to phi=0"] = c["KL per sample I"].iloc[0] / c["KL per sample I"]
c.to_csv(os.path.join(OUT, "e7_information.csv"), index=False)
print("done")
