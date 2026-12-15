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


def test_no_shortcut_means_no_difference():
    reg = w.LazyRegion(1600, 288, 1)
    up, now = w.wave_packet(8192, 0.2, 120, 600, 0.5)
    f, _ = w.simulate(up, now, reg, 1500, 0.5, "fine", detectors=(2000,))
    z, _ = w.simulate(up, now, reg, 1500, 0.5, "lazy", detectors=(2000,))
    assert np.allclose(f[2000], z[2000])


def test_exact_transfer_matches_simulation():
    reg = w.LazyRegion(1600, 576, 4)
    d_down = reg.hi + 600
    up, now = w.wave_packet(8192, 0.1, 120, 600, 0.5)
    steps = int((2 * 576 + 1400 + 900) / 0.5)
    f, _ = w.simulate(up, now, reg, steps, 0.5, "fine", detectors=(1200, d_down))
    z, _ = w.simulate(up, now, reg, steps, 0.5, "lazy", detectors=(1200, d_down))
    pd, pu = w.predict_lazy_traces(f[d_down][0], f[1200][0], reg, 1200, 0.5)
    E = np.sum(f[d_down][0] ** 2)
    assert np.sum((pd - z[d_down][0]) ** 2) < 1e-4 * E
    assert np.sum((pu - (z[1200][0] - f[1200][0])) ** 2) < 1e-4 * E


def test_adaptive_with_huge_threshold_equals_lazy_and_tiny_equals_fine():
    reg = w.LazyRegion(1600, 288, 4)
    up, now = w.wave_packet(8192, 0.1, 120, 600, 0.5)
    z, _ = w.simulate(up, now, reg, 3000, 0.5, "lazy", detectors=(2500,))
    a, fr = w.simulate(up, now, reg, 3000, 0.5, "adaptive", theta=1e9, detectors=(2500,))
    assert np.allclose(z[2500], a[2500]) and fr[0] == 1.0
    f, _ = w.simulate(up, now, reg, 3000, 0.5, "fine", detectors=(2500,))
    b, fr = w.simulate(up, now, reg, 3000, 0.5, "adaptive", theta=-1.0, detectors=(2500,))
    assert np.allclose(f[2500], b[2500]) and fr[0] == 0.0


def test_two_term_phase_formula_matches_exact_solver():
    for c, k, L in [(2, 0.05, 768), (4, 0.05, 1536), (3, 0.025, 768)]:
        om = 4 * np.arcsin(np.sin(k / 2) * 0.5)
        T, _ = w.lazy_transfer(om, w.LazyRegion(1600, L, c), 0.5)
        assert abs(np.angle(T) - w.lazy_phase_leading(k, c, L)) < 0.05 * abs(w.lazy_phase_leading(k, c, L)) + 1e-4


def test_c_kernel_matches_numpy():
    from simdetect import fast
    for edges in ("linear", "patched"):
        reg = w.LazyRegion(1600, 288, 4, edges)
        up, now = w.wave_packet(8192, 0.1, 120, 600, 0.5)
        bp, bn = w.background_field(8192, 0.02, 0.5, seed=1)
        for pol, th in [("fine", None), ("lazy", None), ("adaptive", 0.05), ("incoming", 0.05)]:
            a, fa = w.simulate(up + bp, now + bn, reg, 2500, 0.5, pol, theta=th, detectors=(1200, 2500))
            b, fb = fast.simulate(up + bp, now + bn, reg, 2500, 0.5, pol, theta=th, detectors=(1200, 2500))
            for d in (1200, 2500):
                assert np.allclose(a[d], b[d], atol=1e-10)
            assert abs(fa[0] - fb[0]) < 1e-12


def test_packet_peak_equals_amplitude():
    for k0 in (0.05, 0.1, 0.2):
        _, now = w.wave_packet(8192, k0, 120, 600, 0.5, amp=0.3)
        assert abs(np.abs(now).max() - 0.3) < 0.01
