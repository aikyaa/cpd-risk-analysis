"""SUPPLEMENTARY (not part of the report/slides).
Experiment 5: real data (Numenta Anomaly Benchmark, 47 real series).
For each series take the longest stretch outside the labelled anomaly windows, learn on its first half,
test on its second half: realised false-alarm rate, and delays for shifts of 1 SD injected at random times."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd, json, glob
from cpdrisk import (cusum_path, calibrate, cvar, block_bootstrap, auto_block, fit_ar, whiten, ar_detectors,
                     iid_candidates, alarm_times, delays)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "nab")
OUT = os.path.join(HERE, "..", "..", "results", "supplementary")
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
    """Run a detector with restart after each alarm; return number of alarms over x (T,)."""
    n, s, alarms = len(x), 0, 0
    while s < n:
        p = stat_fn(x[s:, None])[:, 0]
        hit = np.nonzero(p >= h)[0]
        if len(hit) == 0:
            break
        alarms += 1
        s += hit[0] + 1
    return alarms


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
    taus = rng.integers(8, len(test) - L, M)
    win = np.stack([test[t - 8:t + L] for t in taus], axis=1)       # (L+8) x M, with 8 samples of history
    win_shift = win.copy(); win_shift[8:] += theta
    designs = {}
    pre = block_bootstrap(rng, cal, T_sim, n_sim, block)
    post = block_bootstrap(rng, cal, T_post, n_post, block) + theta
    for name, det in iid_candidates(theta).items():
        h = calibrate(det(pre), T_sim, target)
        est = cvar(delays(det(post), h, T_post))
        designs[name] = (det, h, est, None)
    hA = calibrate(cusum_path(rng.standard_normal((T_sim, n_sim)) - theta / 2), T_sim, target)
    designs["CUSUM, Gaussian-model h"] = (iid_candidates(theta)["CUSUM"], hA, np.nan, None)
    phi, sig = fit_ar(cal)
    delta, ardets = ar_detectors(phi, sig, theta)
    z = whiten(cal, phi)[len(phi):] / sig
    zpre = block_bootstrap(rng, z, T_sim, n_sim, max(10, block // 5 if len(phi) else block))
    zpost = block_bootstrap(rng, z, T_post, n_post, max(10, block // 5 if len(phi) else block)) + delta
    for name, det in ardets.items():
        h = calibrate(det(zpre), T_sim, target)
        est = cvar(delays(det(zpost), h, T_post))
        designs[name] = (det, h, est, (phi, sig))
    chosen = min((k for k in designs if not np.isnan(designs[k][2])), key=lambda k: designs[k][2])
    # 95% bootstrap upper bound on h (resample the calibration record, relearn h 20 times)
    def bound(det, rec, blk):
        hs = [calibrate(det(block_bootstrap(rng, block_bootstrap(rng, rec, len(rec), 1, blk)[:, 0], T_sim, n_sim, blk)), T_sim, target)
              for _ in range(20)]
        return float(np.quantile(hs, 0.95))
    zblk = max(10, block // 5 if len(phi) else block)
    hb_cache = {}
    for name in dict.fromkeys(["CUSUM", "Huber c=1", "AR-CUSUM", "AR-Huber", chosen]):
        det, h, est, ar = designs[name]
        hb_cache[name] = max(h, bound(det, cal, block) if ar is None else bound(det, z, zblk))
    for name in ["CUSUM", "Huber c=1", "AR-CUSUM", "AR-Huber"]:
        det, h, est, ar = designs[name]
        designs[name + " + 95% bound"] = (det, hb_cache[name], np.nan, ar)
    det, h, est, ar = designs[chosen]
    designs["Method C + 95% bound"] = (det, hb_cache[chosen], np.nan, ar)
    designs["Method C"] = designs[chosen]
    for name, (det, h, est, ar) in designs.items():
        if ar is None:
            xs, wd = test, win_shift[8:]
        else:
            xs = whiten(test, ar[0]) / ar[1]
            wd = (whiten(win_shift, ar[0]) / ar[1])[8:]
        fa = count_alarms(det, xs, h)
        d = delays(det(wd), h, L)
        rows.append({"series": os.path.relpath(path, DATA), "n quiet": len(q), "n test": len(test), "block": block,
                     "AR order": len(phi), "phi sum": float(np.sum(phi)), "method": name, "h": h, "est CVaR95": est,
                     "chosen by Method C": name == chosen, "bound": "bound" in name, "false alarms": fa, "test ARL2FA": len(test) / max(fa, 1e-9),
                     "CVaR95": cvar(d), "ADD": d.mean(), "Var": d.var(), "P(D>30)": np.mean(d > deadline), "censored": np.mean(d >= L),
                     "lag1 autocorr": np.corrcoef(cal[:-1], cal[1:])[0, 1],
                     "kurtosis": float(pd.Series(cal).kurt()), "skew": float(pd.Series(cal).skew())})
    print(os.path.basename(path), len(q), "chosen:", chosen, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e5_real_full.csv"), index=False)
print("done")
