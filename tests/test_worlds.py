import functools
import numpy as np
from simdetect import worlds as w, observers as ob


def test_full_field_simulation_matches_dispersion_formula():
    for mode in [(3, 0), (2, 2), (5, 1)]:
        measured, (kx, ky) = w.measure_omega_full_field(48, mode, a=1.0, dt=0.3)
        assert abs(measured - w.omega_grid(kx, ky, 1.0, 0.3)) < 1e-6 * measured


def test_leading_order_grid_anisotropy():
    x = 0.2
    v_axis = w.omega_grid(1.0, 0.0, x)
    v_diag = w.omega_grid(np.sqrt(0.5), np.sqrt(0.5), x)
    # cos(4 theta) is +1 on axis, -1 on diagonal: difference = 2 * amplitude
    assert abs((v_diag - v_axis) / 2 - ob.grid_anisotropy_amplitude(x)) < 0.02 * x**2 / 96


def test_false_alarm_rate_in_exact_world():
    p = ob.power(w.omega_exact, 1.0, 2000, 1e-3, trials=1500, seed=11)
    assert p["anisotropic"] < 0.03 and p["scale_dependent"] < 0.03


def test_odd_exact_world_is_not_called_a_grid():
    fn = functools.partial(w.omega_odd_exact, eps=1e-3)
    p = ob.power(fn, 1.0, 2000, 1e-3, trials=500, seed=5)
    assert p["anisotropic"] > 0.95 and p["grid_like"] < 0.05


def test_power_matches_theory_midrange():
    x, n, s = 0.25, 2000, 1e-3
    p = ob.power(functools.partial(w.omega_grid, a=x), 1.0, n, s, trials=800, seed=2)
    assert abs(p["anisotropic"] - ob.predicted_isotropy_power(x, n // 2, s)) < 0.08


def test_watching_makes_no_difference_without_shortcut():
    ring = w.LazyRing(coarsen=1)
    assert np.allclose(ring.run(0.2, True, steps=800), ring.run(0.2, False, steps=800))


def test_lazy_shortcut_keeps_wave_speed_to_leading_order():
    # a long wave crossing a mildly coarsened stretch should arrive almost unchanged
    base = w.LazyRing(coarsen=1).run(0.025, True)
    lazy = w.LazyRing(coarsen=2).run(0.025, False)
    assert np.sum((lazy - base) ** 2) < 1e-3 * np.sum(base**2)
