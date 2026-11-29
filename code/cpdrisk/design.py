"""Algorithm B (threshold from quiet data) and Method C (detector + threshold from quiet data)."""
import numpy as np
from .core import (THETA, cusum_path, sr_path, ewma_path, fit_ar, whiten, ar_detectors, calibrate, delays,
                   cvar, block_bootstrap, alarm_times, arl)


def iid_candidates(theta=THETA):
    return {
        "CUSUM": lambda x: cusum_path(theta * x - theta ** 2 / 2),
        "Shiryaev-Roberts": lambda x: sr_path(x, theta),
        "EWMA": ewma_path,
        "Huber c=0.5": lambda x: cusum_path(np.clip(x - theta / 2, -0.5, 0.5)),
        "Huber c=1": lambda x: cusum_path(np.clip(x - theta / 2, -1, 1)),
        "Huber c=2": lambda x: cusum_path(np.clip(x - theta / 2, -2, 2)),
        "Sign-CUSUM": lambda x: cusum_path(np.sign(x - theta / 2)),
    }


def learn_h(rng, quiet, det, target, T=2000, n=500, block=50):
    """Algorithm B: block-bootstrap the quiet record into no-change runs and bisect h."""
    return calibrate(det(block_bootstrap(rng, quiet, T, n, block)), T, target)


def design_from_record(rng, quiet, target=500, theta=THETA, use_ar=False, T_pre=2000, n_pre=500,
                       T_post=1000, n_post=2000, block=50, deadline=30):
    """Method C over the seven configurations of the five detectors. Returns one dict per candidate with h and
    estimated delay risk. use_ar=True adds the AR-whitened variants used only in the supplementary experiments."""
    out = []
    pre = block_bootstrap(rng, quiet, T_pre, n_pre, block)
    post = block_bootstrap(rng, quiet, T_post, n_post, block) + theta
    for name, det in iid_candidates(theta).items():
        h = calibrate(det(pre), T_pre, target)
        d = delays(det(post), h, T_post)
        out.append({"detector": name, "h": h, "est CVaR95": cvar(d), "est P(D>30)": np.mean(d > deadline),
                    "phi": None, "sigma": None})
    if use_ar:
        phi, sigma = fit_ar(quiet)
        p = len(phi)
        z = whiten(quiet - quiet.mean(), phi)[p:] / sigma
        delta, dets = ar_detectors(phi, sigma, theta)
        zpre = block_bootstrap(rng, z, T_pre, n_pre, block)
        zpost = block_bootstrap(rng, z, T_post, n_post, block) + delta
        for name, det in dets.items():
            h = calibrate(det(zpre), T_pre, target)
            d = delays(det(zpost), h, T_post)
            out.append({"detector": name, "h": h, "est CVaR95": cvar(d), "est P(D>30)": np.mean(d > deadline),
                        "phi": phi, "sigma": sigma, "mean": quiet.mean()})
    return out


def ar_truth_paths(rng, noise_fn, phi, sigma, mean, theta, T_ref, n_ref, T_post, n_post, kind):
    """Fresh no-change and post-change residual arrays for an AR detector fitted on one record."""
    p = len(phi)
    burn = 8
    pre = noise_fn(rng, kind, T_ref + burn, n_ref)
    zpre = (whiten(pre - mean, phi) / sigma)[burn:]
    x = noise_fn(rng, kind, T_post + burn, n_post)
    x[burn:] += theta
    zpost = (whiten(x - mean, phi) / sigma)[burn:]
    return zpre, zpost
