"""Experiment 2: learning the CUSUM threshold from quiet data (Algorithm B).
(a) data requirement, (b) extrapolation alternative, (c) bootstrap upper bound, (d) block length,
(e) change hidden in the record + chunk check, (f) noise-level drift."""
import numpy as np, pandas as pd, os
from cpdrisk import make_noise, cusum_path, calibrate, alarm_times, arl, block_bootstrap, auto_block

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(21)
theta, target = 1.0, 500
T_sim, n_sim = 2000, 500
T_ref, n_ref = 6000, 2000
noises = ["Gaussian", "Student-t3", "AR(1)", "GARCH"]
cus = lambda x: cusum_path(x - theta / 2)


def learn_h(q, block=50):
    return calibrate(cus(block_bootstrap(rng, q, T_sim, n_sim, block)), T_sim, target)


def learn_h_extrap(q, lo=50, hi=200, block=50):
    path = cus(block_bootstrap(rng, q, T_sim, n_sim, block))
    hs = np.linspace(calibrate(path, T_sim, lo), calibrate(path, T_sim, hi), 8)
    b, a = np.polyfit(hs, [np.log(arl(alarm_times(path, h), T_sim)) for h in hs], 1)
    return (np.log(target) - a) / b


ref, post, h_true = {}, {}, {}
for k in noises + ["AR(1) phi=0.9"]:
    ref[k] = cus(make_noise(rng, k, T_ref, n_ref))
    post[k] = cus(make_noise(rng, k, 2000, 4000) + theta)
    h_true[k] = calibrate(ref[k], T_ref, target)
true_arl = lambda k, h: arl(alarm_times(ref[k], h), T_ref)


def true_add(k, h):
    d = alarm_times(post[k], h); d[np.isnan(d)] = 2000
    return d.mean()


# Gaussian-model threshold (Algorithm A) on each noise
hA = h_true["Gaussian"]
pd.DataFrame([{"noise": k, "ARL2FA with Gaussian-model h": true_arl(k, hA)} for k in noises]).to_csv(os.path.join(OUT, "e2_model_h.csv"), index=False)

# (a) data requirement
rows = []
for k in noises:
    for n_q in [500, 1000, 2000, 5000, 10000]:
        for r in range(20):
            h = learn_h(make_noise(rng, k, n_q, 1)[:, 0])
            rows.append({"noise": k, "length": n_q, "h": h, "true ARL2FA": true_arl(k, h)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e2_length.csv"), index=False)
print("a", flush=True)

# (b) extrapolation
rows = []
for k in noises:
    for n_q in [500, 2000, 10000]:
        for r in range(20):
            q = make_noise(rng, k, n_q, 1)[:, 0]
            for name, h in [("direct", learn_h(q)), ("extrapolated", learn_h_extrap(q))]:
                rows.append({"noise": k, "length": n_q, "method": name, "true ARL2FA": true_arl(k, h)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e2_extrap.csv"), index=False)
print("b", flush=True)

# (c) bootstrap bound
rows = []
for k in noises:
    for n_q in [1000, 3000, 10000]:
        for r in range(20):
            q = make_noise(rng, k, n_q, 1)[:, 0]
            h_hat = learn_h(q)
            boots = [learn_h(block_bootstrap(rng, q, n_q, 1, 50)[:, 0]) for _ in range(20)]
            h90, h95, h10 = np.quantile(boots, [0.9, 0.95, 0.1])
            rows.append({"noise": k, "length": n_q, "h_hat": h_hat, "h90": h90, "h95": h95, "width": h90 - h10,
                         "ARL h_hat": true_arl(k, h_hat), "ARL h90": true_arl(k, h90), "ARL h95": true_arl(k, h95),
                         "ADD h_hat": true_add(k, h_hat), "ADD h95": true_add(k, h95), "ADD true": true_add(k, h_true[k])})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e2_bound.csv"), index=False)
print("c", flush=True)

# (d) block length
rows = []
for k in ["AR(1)", "AR(1) phi=0.9"]:
    for r in range(8):
        q = make_noise(rng, k, 10000, 1)[:, 0]
        for b in [1, 5, 20, 50, 200, "auto"]:
            bl = auto_block(q) if b == "auto" else b
            rows.append({"noise": k, "block": str(b), "block used": bl, "true ARL2FA": true_arl(k, learn_h(q, bl))})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e2_block.csv"), index=False)
print("d", flush=True)


# (e) contamination + chunk check
def chunk_check(q, chunks=5, tol=1.5):
    parts = np.array_split(q, chunks)
    hs = np.array([learn_h(p) for p in parts])
    keep = hs - np.median(hs) <= tol
    return np.concatenate([p for p, ok in zip(parts, keep) if ok]), int((~keep).sum())


rows = []
for case in ["clean", "shift 1.0 for 500", "shift 0.5 for 1000"]:
    for r in range(10):
        q = make_noise(rng, "Gaussian", 10000, 1)[:, 0]
        if case == "shift 1.0 for 500":
            q[-500:] += 1.0
        if case == "shift 0.5 for 1000":
            q[4000:5000] += 0.5
        h_raw = learn_h(q)
        qc, dropped = chunk_check(q)
        h_chk = learn_h(qc)
        rows.append({"case": case, "ARL raw": true_arl("Gaussian", h_raw), "ARL checked": true_arl("Gaussian", h_chk),
                     "ADD raw": true_add("Gaussian", h_raw), "ADD checked": true_add("Gaussian", h_chk), "dropped": dropped})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e2_contam.csv"), index=False)
print("e", flush=True)

# (f) drift
rows = []
for s in [0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3]:
    p = cus(s * make_noise(rng, "Gaussian", T_ref, 1000))
    rows.append({"noise SD": s, "true ARL2FA": arl(alarm_times(p, hA), T_ref)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e2_drift.csv"), index=False)
print("done")
