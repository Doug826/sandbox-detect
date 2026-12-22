"""Translate a published photon-timing limit into a bound on how coarse
unwatched space could be, if a simulator carried light across it as a field
on a grid. Order-of-magnitude translation, not a reanalysis of any data.

Input: LHAASO's 95% limit from GRB 221009A on energy-dependent photon speed,
quadratic subluminal case, E_QG,2 > 6.9e11 GeV (arXiv:2402.06009, Table I, the
maximum-likelihood method; its cross-correlation method gives 4.7e11, which
loosens the order-2 spacing by 1.5x). The paper's convention, checked:
    v(E) = c [1 - (3/2) (E / E_QG,2)^2]      (slower at high energy)
Only n = 1 and n = 2 were fitted there, so orders above 2 are an illustration:
they allow the speed deficit the quadratic limit allows at one chosen energy.
Time is treated as continuous and the grid as fixed and uniform.

A grid of spacing h using central differences of order p = 2m carries waves
with  omega^2 = k^2 [1 - C_p (k h)^p],  C_p = 2 (m!)^2 / (2m + 2)!,
so the group speed is  1 - (p + 1) C_p (k h)^p / 2  along a grid axis.
"""
import math

HBARC_GEV_M = 1.973269804e-16          # GeV m
EQG2_GEV = 6.9e11


def c_p(order):
    m = order // 2
    return 2 * math.factorial(m) ** 2 / math.factorial(2 * m + 2)


def spacing_bound(order, e_ref_gev):
    """Largest grid spacing (m) whose speed deficit at e_ref stays within what
    the quadratic limit allows at that energy."""
    deficit = 1.5 * (e_ref_gev / EQG2_GEV) ** 2
    x = (2 * deficit / ((order + 1) * c_p(order))) ** (1.0 / order)   # k h
    return x * HBARC_GEV_M / e_ref_gev


def sampling_bound(e_ref_gev):
    """Two grid points per wavelength: h = pi hbar c / E."""
    return math.pi * HBARC_GEV_M / e_ref_gev


def table(e_refs_gev=(300.0, 1000.0, 5000.0), orders=(2, 4, 6, 8, 16)):
    rows = []
    for e in e_refs_gev:
        for p in orders:
            rows.append([e, p, spacing_bound(p, e)])
        rows.append([e, "sampling limit", sampling_bound(e)])
    return rows
