"""Observers: fixed statistical tests run from inside a world.

An observer can launch plane waves with wavenumber up to k_max in any
direction and time them. Each speed measurement carries Gaussian fractional
noise sigma. The observer has no reference world. It tests two declared
nulls that an unsimulated continuum would satisfy:

  isotropy   - wave speed does not depend on direction
  scale-free - wave speed does not depend on wavelength

A grid breaks both, with the direction pattern growing as wavelength shrinks.
"""
import numpy as np
from scipy import stats


def measure_speeds(omega_fn, k, thetas, sigma, rng):
    kx, ky = k * np.cos(thetas), k * np.sin(thetas)
    v = omega_fn(kx, ky) / k
    return v * (1.0 + sigma * rng.standard_normal(len(thetas)))


def isotropy_pvalue(thetas, v):
    """F-test for a fourfold direction pattern of unknown orientation.

    Fits v = v0 + A cos(4 theta) + B sin(4 theta) against v = v0. Noise level
    is estimated from the residuals, so the observer need not know sigma.
    """
    n = len(v)
    X = np.column_stack([np.ones(n), np.cos(4 * thetas), np.sin(4 * thetas)])
    beta, *_ = np.linalg.lstsq(X, v, rcond=None)
    rss1 = np.sum((v - X @ beta) ** 2)
    rss0 = np.sum((v - v.mean()) ** 2)
    f = ((rss0 - rss1) / 2) / (rss1 / (n - 3))
    return stats.f.sf(f, 2, n - 3), float(np.hypot(beta[1], beta[2]))


def scale_pvalue(v_short, v_long):
    """Welch t-test: is mean speed the same at two wavelengths?"""
    return stats.ttest_ind(v_short, v_long, equal_var=False).pvalue


def run_observer(omega_fn, k_max, n_meas, sigma, rng, alpha=0.01):
    """One observer session. Budget n_meas, split evenly over two wavelengths.

    Returns flags: direction-dependent, wavelength-dependent, and
    'grid-like' = direction pattern at short wavelength AND wavelength
    dependence. The last is the simulator call; direction dependence alone is
    just odd physics.
    """
    half = n_meas // 2
    th1 = rng.uniform(0, 2 * np.pi, half)
    th2 = rng.uniform(0, 2 * np.pi, half)
    v_short = measure_speeds(omega_fn, k_max, th1, sigma, rng)
    v_long = measure_speeds(omega_fn, k_max / 2, th2, sigma, rng)
    p_iso, amp = isotropy_pvalue(th1, v_short)
    p_scale = scale_pvalue(v_short, v_long)
    aniso = p_iso < alpha
    scale = p_scale < alpha
    return {"anisotropic": aniso, "scale_dependent": scale, "grid_like": aniso and scale,
            "amplitude": amp}


def power(omega_fn, k_max, n_meas, sigma, trials=400, seed=0, alpha=0.01):
    """Fraction of observer sessions that raise each flag."""
    rng = np.random.default_rng(seed)
    out = {"anisotropic": 0, "scale_dependent": 0, "grid_like": 0}
    for _ in range(trials):
        r = run_observer(omega_fn, k_max, n_meas, sigma, rng, alpha)
        for key in out:
            out[key] += r[key]
    return {key: val / trials for key, val in out.items()}


# ---- what numerical analysis already predicts -----------------------------

def grid_anisotropy_amplitude(x):
    """Leading-order fourfold speed variation for a grid, x = k * a.

    omega/k = 1 - x^2/32 - (x^2/96) cos(4 theta) + O(x^4)
    """
    return x**2 / 96.0


def predicted_isotropy_power(x, n_half, sigma, alpha=0.01):
    """Power of the isotropy F-test from the leading-order amplitude."""
    lam = n_half * grid_anisotropy_amplitude(x) ** 2 / (2 * sigma**2)
    crit = stats.f.isf(alpha, 2, n_half - 3)
    return stats.ncf.sf(crit, 2, n_half - 3, lam)


def hidden_spacing(k_max, n_half, sigma, z=3.0):
    """Largest grid spacing that stays under a z-sigma isotropy detection."""
    amp = z * sigma * np.sqrt(2.0 / n_half)
    return np.sqrt(96.0 * amp) / k_max


def hidden_spacing_scale(k_max, n_half, sigma, z=3.0):
    """Largest grid spacing that stays under a z-sigma wavelength (scale) test.

    Mean speed is 1 - x^2/32 at k_max and 1 - x^2/128 at k_max/2, so the two
    differ by 3 x^2 / 128, measured with standard error sigma sqrt(2 / n_half).
    """
    se = sigma * np.sqrt(2.0 / n_half)
    return np.sqrt(128.0 * z * se / 3.0) / k_max


def hidden_spacing_both(k_max, n_half, sigma, z=3.0):
    return min(hidden_spacing(k_max, n_half, sigma, z), hidden_spacing_scale(k_max, n_half, sigma, z))
