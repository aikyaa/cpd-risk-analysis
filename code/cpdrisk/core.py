"""Core building blocks: noise models, detectors, threshold calibration, delay metrics."""
import numpy as np

THETA = 1.0

# ----------------------------------------------------------------------------- noise models

def ar1(rng, T, n, phi=0.6):
    e = rng.standard_normal((T, n))
    x = np.zeros((T, n))
    x[0] = e[0]
    for t in range(1, T):
        x[t] = phi * x[t - 1] + np.sqrt(1 - phi ** 2) * e[t]
    return x


def garch(rng, T, n, omega=0.05, alpha=0.1, beta=0.85, burn=500):
    """GARCH(1,1): i.i.d. Gaussian innovations z_t drive x_t = sigma_t z_t. The observations x_t are
    uncorrelated but dependent (volatility clustering) and heavier-tailed than Gaussian.
    Long-run variance omega / (1 - alpha - beta) = 1. A burn-in removes the start-up transient."""
    z = rng.standard_normal((T + burn, n))
    x = np.zeros((T + burn, n))
    var = np.full(n, omega / (1 - alpha - beta))
    prev = np.zeros(n)
    for t in range(T + burn):
        var = omega + alpha * prev ** 2 + beta * var
        x[t] = np.sqrt(var) * z[t]
        prev = x[t]
    return x[burn:]


def make_noise(rng, kind, T, n):
    """T x n array, mean 0 and variance 1 for every kind."""
    if kind == "Gaussian":
        return rng.standard_normal((T, n))
    if kind == "Laplace":
        return rng.laplace(0, 1 / np.sqrt(2), (T, n))
    if kind == "Student-t3":
        return rng.standard_t(3, (T, n)) / np.sqrt(3)
    if kind.startswith("Student-t df="):
        df = float(kind.split("=")[1])
        return rng.standard_t(df, (T, n)) / np.sqrt(df / (df - 2))
    if kind == "Impulsive" or kind.startswith("Impulsive p="):
        p = 0.02 if kind == "Impulsive" else float(kind.split("=")[1])
        x = rng.standard_normal((T, n))
        spikes = rng.random((T, n)) < p
        x[spikes] *= 8
        return x / np.sqrt(1 - p + p * 64)
    if kind == "Skewed":
        s = 0.8
        x = np.exp(s * rng.standard_normal((T, n)))
        return (x - np.exp(s ** 2 / 2)) / np.sqrt((np.exp(s ** 2) - 1) * np.exp(s ** 2))
    if kind == "AR(1)":
        return ar1(rng, T, n, 0.6)
    if kind.startswith("AR(1) phi="):
        return ar1(rng, T, n, float(kind.split("=")[1]))
    if kind == "GARCH":
        return garch(rng, T, n)
    raise ValueError(kind)


NOISES = ["Gaussian", "Laplace", "Student-t3", "Impulsive", "Skewed", "AR(1)", "GARCH"]

# ----------------------------------------------------------------------------- detectors
# every detector maps a T x n data array to a T x n array of its statistic; alarm when statistic >= h

def cusum_path(y):
    W = np.zeros(y.shape[1], dtype=np.float32)
    path = np.empty(y.shape, dtype=np.float32)
    for t in range(y.shape[0]):
        W = np.maximum(0, W + y[t])
        path[t] = W
    return path


def sr_path(x, theta=THETA):
    logR = np.full(x.shape[1], -np.inf)
    path = np.empty(x.shape, dtype=np.float32)
    for t in range(x.shape[0]):
        logR = np.logaddexp(0, logR) + theta * x[t] - theta ** 2 / 2
        path[t] = logR
    return path


def ewma_path(x, lam=0.2):
    z = np.zeros(x.shape[1])
    path = np.empty(x.shape, dtype=np.float32)
    for t in range(x.shape[0]):
        z = lam * x[t] + (1 - lam) * z
        path[t] = z
    return path


def make_detectors(theta=THETA):
    return {
        "CUSUM": lambda x: cusum_path(theta * x - theta ** 2 / 2),
        "Shiryaev-Roberts": lambda x: sr_path(x, theta),
        "EWMA": ewma_path,
        "Huber-CUSUM": lambda x: cusum_path(np.clip(x - theta / 2, -1, 1)),
        "Sign-CUSUM": lambda x: cusum_path(np.sign(x - theta / 2)),
    }


DETECTORS = make_detectors()
DETS = list(DETECTORS)

# ----------------------------------------------------------------------------- AR whitening

def fit_ar(q, pmax=8):
    """Least-squares AR(p) fit on a 1-D record, p chosen by BIC (p = 0 allowed)."""
    x = q - q.mean()
    n = len(x)
    best = (n * np.log(x.var()), np.zeros(0), x.std())
    for p in range(1, pmax + 1):
        Y = x[p:]
        X = np.column_stack([x[p - i:n - i] for i in range(1, p + 1)])
        phi, *_ = np.linalg.lstsq(X, Y, rcond=None)
        resid = Y - X @ phi
        bic = len(Y) * np.log(resid.var()) + p * np.log(len(Y))
        if bic < best[0]:
            best = (bic, phi, resid.std())
    return best[1], best[2]


def whiten(x, phi):
    """Residuals e_t = x_t - sum_i phi_i x_{t-i} along axis 0 (zero history before the start)."""
    e = np.array(x, dtype=float, copy=True)
    for i, ph in enumerate(phi, start=1):
        e[i:] -= ph * x[:-i]
    return e


def ar_detectors(phi, sigma, theta=THETA):
    """Detectors acting on standardised residuals z; a mean shift theta becomes a residual shift delta."""
    delta = theta * (1 - np.sum(phi)) / sigma
    return delta, {
        "AR-CUSUM": lambda z: cusum_path(delta * z - delta ** 2 / 2),
        "AR-Huber": lambda z: cusum_path(np.clip(z - delta / 2, -1, 1)),
    }

# ----------------------------------------------------------------------------- calibration and metrics

def alarm_times(path, h):
    crossed = path >= h
    times = crossed.argmax(axis=0) + 1.0
    times[~crossed.any(axis=0)] = np.nan
    return times


def arl(times, T):
    """Censored exponential MLE: total observed time / number of alarms."""
    alarms = ~np.isnan(times)
    if alarms.sum() == 0:
        return np.inf
    return (np.nansum(times) + T * (~alarms).sum()) / alarms.sum()


def calibrate(path, T, target, iters=30):
    """Smallest h (up to bisection precision) with ARL2FA >= target. ARL2FA is non-decreasing in h."""
    lo, hi = float(path.min()), float(path.max())
    for _ in range(iters):
        h = (lo + hi) / 2
        if arl(alarm_times(path, h), T) < target:
            lo = h
        else:
            hi = h
    return hi


def delays(path, h, T):
    d = alarm_times(path, h)
    d[np.isnan(d)] = T
    return d


def cvar(d, a=0.95):
    d = np.sort(d)
    return d[int(np.floor(a * len(d))):].mean()


def metrics(d, deadline=30, gamma=0.05, horizon=None):
    """Delay metrics. Tail rate r assumes P(D > d) ~ C exp(-r d) between the 90th and 99th percentiles
    (geometric-type tail of a positively drifting random walk); entropic risk is finite only if r > gamma,
    and its Monte Carlo estimate has finite variance only if r > 2 gamma, so it is flagged on the estimated r."""
    p90, p95, p99 = np.percentile(d, [90, 95, 99])
    r = np.log(10) / max(p99 - p90, 1e-9)
    out = {"ADD": d.mean(), "Var": d.var(), "SD": d.std(), "VaR95": p95, "CVaR95": cvar(d),
           "P(D>30)": np.mean(d > deadline), "tail rate r": r,
           "entropic": np.log(np.mean(np.exp(gamma * d))) / gamma, "entropic valid": r > 2 * gamma}
    if horizon is not None:
        out["censored share"] = np.mean(d >= horizon)
    return out


def bootstrap_ci(d, B=1000, seed=0, level=0.95):
    """Percentile bootstrap CIs (resampling runs) for ADD, Var and CVaR95."""
    rng = np.random.default_rng(seed)
    n = len(d)
    stats = np.empty((B, 3))
    for b in range(B):
        s = d[rng.integers(0, n, n)]
        stats[b] = (s.mean(), s.var(), cvar(s))
    lo, hi = np.quantile(stats, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return {"ADD lo": lo[0], "ADD hi": hi[0], "Var lo": lo[1], "Var hi": hi[1], "CVaR95 lo": lo[2], "CVaR95 hi": hi[2]}


def block_bootstrap(rng, quiet, T, n, block=50):
    starts = rng.integers(0, len(quiet) - block + 1, (T // block + 1, n))
    idx = (starts[:, None, :] + np.arange(block)[None, :, None]).reshape(-1, n)[:T]
    return quiet[idx]


def auto_block(quiet, cut=0.1, lo=10):
    x = quiet - quiet.mean()
    for lag in range(1, 200):
        if abs(np.corrcoef(x[:-lag], x[lag:])[0, 1]) < cut:
            return max(lo, 5 * lag)
    return 1000
