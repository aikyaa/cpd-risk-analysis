"""Experiment 5 (appendix, preliminary): real data from the Numenta Anomaly Benchmark.
For each stream take the longest stretch outside the labelled anomaly windows; learn on its first half and test on
its second half. Four methods, all from the five-detector study: CUSUM with a Gaussian-model threshold, CUSUM and
Huber-CUSUM (c = 1) with thresholds learned from the quiet half, and Method C over the seven configurations.
Reported: realised false-alarm rate on the held-out half and delays for injected 1-SD shifts."""
import numpy as np, pandas as pd, os, json, glob
from cpdrisk import cusum_path, calibrate, cvar, block_bootstrap, auto_block, iid_candidates, delays

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "nab")
OUT = os.path.join(HERE, "..", "results")
rng = np.random.default_rng(51)
theta, target, deadline = 1.0, 200, 30
T_sim, n_sim, T_post, n_post = 2000, 500, 600, 1000
M, L = 300, 500
windows = json.load(open(os.path.join(DATA, "combined_windows.json")))


def quiet_stretch(path):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    bad = np.zeros(len(df), bool)
    for a, b in windows[os.path.relpath(path, DATA)]:
        bad |= (df.timestamp >= pd.Timestamp(a)) & (df.timestamp <= pd.Timestamp(b))
    best, cur, start, bs = 0, 0, 0, 0
    for i, v in enumerate(np.r_[bad, True]):
        if not v:
            if cur == 0:
                start = i
            cur += 1
        else:
            if cur > best:
                best, bs = cur, start
            cur = 0
    return df.value.values[bs:bs + best].astype(float)


def count_alarms(stat_fn, x, h):
    """Run a detector with restart after each alarm; return the number of alarms over x."""
    n, s, alarms = len(x), 0, 0
    while s < n:
        p = stat_fn(x[s:, None])[:, 0]
        hit = np.nonzero(p >= h)[0]
        if len(hit) == 0:
            break
        alarms += 1
        s += hit[0] + 1
    return alarms


cands = iid_candidates(theta)
hA = calibrate(cusum_path(rng.standard_normal((T_sim, n_sim)) - theta / 2), T_sim, target)
rows = []
for path in sorted(glob.glob(os.path.join(DATA, "real*", "*.csv"))):
    q = quiet_stretch(path)
    if len(q) < 2000:
        continue
    cal, test = q[: len(q) // 2], q[len(q) // 2:]
    mu, sd = cal.mean(), cal.std()
    if sd == 0:
        continue
    cal, test = (cal - mu) / sd, (test - mu) / sd
    block = int(min(auto_block(cal), len(cal) // 20))
    taus = rng.integers(0, len(test) - L, M)
    win = np.stack([test[t:t + L] for t in taus], axis=1) + theta
    pre = block_bootstrap(rng, cal, T_sim, n_sim, block)
    post = block_bootstrap(rng, cal, T_post, n_post, block) + theta
    learned = {}
    for name, det in cands.items():
        h = calibrate(det(pre), T_sim, target)
        learned[name] = (h, cvar(delays(det(post), h, T_post)))
    chosen = min(learned, key=lambda k: learned[k][1])
    methods = {"CUSUM, Gaussian-model h": ("CUSUM", hA), "CUSUM, learned h": ("CUSUM", learned["CUSUM"][0]),
               "Huber c=1, learned h": ("Huber c=1", learned["Huber c=1"][0]), "Method C": (chosen, learned[chosen][0])}
    for name, (dname, h) in methods.items():
        det = cands[dname]
        fa = count_alarms(det, test, h)
        d = delays(det(win), h, L)
        rows.append({"series": os.path.relpath(path, DATA), "n quiet": len(q), "n test": len(test), "block": block,
                     "method": name, "detector": dname, "h": h, "false alarms": fa, "test ARL2FA": len(test) / max(fa, 1e-9),
                     "CVaR95": cvar(d), "ADD": d.mean(), "Var": d.var(), "P(D>30)": np.mean(d > deadline),
                     "censored": np.mean(d >= L), "lag1 autocorr": np.corrcoef(cal[:-1], cal[1:])[0, 1],
                     "kurtosis": float(pd.Series(cal).kurt()), "skew": float(pd.Series(cal).skew())})
    print(os.path.basename(path), len(q), "Method C chose:", chosen, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e5_real.csv"), index=False)
print("done")
