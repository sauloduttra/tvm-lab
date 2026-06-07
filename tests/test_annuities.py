"""Annuities: closed form == brute-force geometric sum, the due/perpetuity/
growing relations, and the two removable-singularity limits (r->0, g->r)."""
from __future__ import annotations

import numpy as np
import pytest

from tvm import (
    annuity_payment,
    fv_annuity_due,
    fv_ordinary_annuity,
    future_value,
    pv_annuity_due,
    pv_growing_annuity,
    pv_growing_perpetuity,
    pv_ordinary_annuity,
    pv_perpetuity,
)
from tvm.annuities import AnnuitySchedule, _brute_force_fv, _brute_force_pv


# ----- closed form == explicit term-by-term sum ----------------------------

def test_pv_ordinary_equals_brute_sum():
    assert np.isclose(pv_ordinary_annuity(100, 0.08, 5), 399.2710037078088, rtol=1e-12)
    assert np.isclose(pv_ordinary_annuity(100, 0.08, 5),
                      _brute_force_pv([100] * 5, 0.08), rtol=1e-12)
    # large N (looser, per cancellation note)
    assert np.isclose(pv_ordinary_annuity(100, 0.08, 200),
                      _brute_force_pv([100] * 200, 0.08), rtol=1e-10)


def test_fv_ordinary_equals_brute_sum():
    assert np.isclose(fv_ordinary_annuity(100, 0.08, 5), 586.6600960000006, rtol=1e-12)
    assert np.isclose(fv_ordinary_annuity(100, 0.08, 5),
                      _brute_force_fv([100] * 5, 0.08), rtol=1e-12)


def test_annuity_schedule_oracle():
    sched = AnnuitySchedule.level(100, 0.08, 5)
    assert np.isclose(sched.pv(), pv_ordinary_annuity(100, 0.08, 5), rtol=1e-12)
    assert np.isclose(sched.fv(), fv_ordinary_annuity(100, 0.08, 5), rtol=1e-12)


# ----- PV and FV of the same annuity tied by the single-sum factor ---------

def test_annuity_fv_pv_link():
    pv = pv_ordinary_annuity(100, 0.08, 5)
    fv = fv_ordinary_annuity(100, 0.08, 5)
    assert np.isclose(fv, pv * 1.08 ** 5, rtol=1e-12)
    assert np.isclose(fv, future_value(pv, 0.08, 5), rtol=1e-12)


# ----- annuity-due = ordinary * (1+r), both PV and FV ----------------------

def test_annuity_due_factor():
    a, r, n = 1000.0, 0.08, 3
    assert np.isclose(pv_annuity_due(a, r, n) / pv_ordinary_annuity(a, r, n),
                      1 + r, rtol=1e-12)
    assert np.isclose(fv_annuity_due(a, r, n) / fv_ordinary_annuity(a, r, n),
                      1 + r, rtol=1e-12)
    # strictly larger than ordinary for r > 0
    assert pv_annuity_due(a, r, n) > pv_ordinary_annuity(a, r, n)
    # corrected CFA anchors (A=300, r=8%, N=5)
    assert np.isclose(pv_ordinary_annuity(300, 0.08, 5), 1197.813, atol=1e-2)
    assert np.isclose(pv_annuity_due(300, 0.08, 5), 1293.638, atol=1e-2)


def test_annuity_due_equals_ordinary_at_zero_rate():
    assert pv_annuity_due(500, 0.0, 10) == pv_ordinary_annuity(500, 0.0, 10)


# ----- r -> 0 removable singularity -> N*A ---------------------------------

def test_annuity_zero_rate_limit_exact():
    assert pv_ordinary_annuity(500, 0.0, 10) == 5000.0
    assert fv_ordinary_annuity(500, 0.0, 10) == 5000.0


def test_annuity_zero_rate_limit_sweep():
    a, n = 500.0, 10
    for r in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        for fn in (pv_ordinary_annuity, fv_ordinary_annuity):
            rel = abs(fn(a, r, n) - n * a) / (n * a)
            assert rel <= r * (n + 1)           # scale-aware bound


# ----- perpetuity is the N -> inf limit of the ordinary annuity ------------

def test_perpetuity_value_and_limit():
    assert pv_perpetuity(10, 0.05) == 200.0
    a, r, n = 10.0, 0.05, 2000
    residual = (a / r) * (1 + r) ** (-n)
    assert abs(pv_ordinary_annuity(a, r, n) - a / r) <= residual + 1e-12 * (a / r)


def test_perpetuity_requires_positive_rate():
    with pytest.raises(ValueError):
        pv_perpetuity(10, 0.0)


# ----- growing annuity: g=0 reduction and g->r limit -----------------------

def test_growing_annuity_zero_growth_reduces():
    assert np.isclose(pv_growing_annuity(100, 0.08, 0.0, 5),
                      pv_ordinary_annuity(100, 0.08, 5), rtol=1e-12)


def test_growing_annuity_g_equals_r_limit():
    assert np.isclose(pv_growing_annuity(100, 0.07, 0.07, 10),
                      1000.0 / 1.07, rtol=1e-12)
    assert np.isclose(pv_growing_annuity(100, 0.07, 0.07, 10),
                      934.5794392523364, rtol=1e-12)


def test_growing_annuity_continuity_near_g_eq_r():
    a, r, n = 100.0, 0.07, 10
    limit = n * a / (1 + r)
    for d in (1e-3, 1e-4, 1e-5):
        rel = abs(pv_growing_annuity(a, r, r - d, n) - limit) / limit
        assert rel <= n * d                     # scale-aware band ~ |g-r|


def test_growing_perpetuity_value_limit_and_guard():
    assert pv_growing_perpetuity(10, 0.08, 0.03) == 200.0
    # N -> inf limit of the growing annuity
    assert np.isclose(pv_growing_annuity(10, 0.08, 0.03, 5000),
                      pv_growing_perpetuity(10, 0.08, 0.03), rtol=1e-12)
    for r, g in ((0.03, 0.03), (0.02, 0.05)):
        with pytest.raises(ValueError):
            pv_growing_perpetuity(10, r, g)


# ----- amortizing payment is the exact inverse of pv_ordinary_annuity ------

def test_annuity_payment_round_trip():
    pv, r, n = 200_000.0, 0.005, 360       # 30-yr monthly mortgage
    pmt = annuity_payment(pv, r, n)
    assert np.isclose(pv_ordinary_annuity(pmt, r, n), pv, rtol=1e-12)


def test_annuity_payment_zero_rate():
    assert annuity_payment(1200, 0.0, 12) == 100.0
    assert pv_ordinary_annuity(100, 0.0, 12) == 1200.0


# ----- single-period reductions --------------------------------------------

def test_annuity_n1_reductions():
    assert np.isclose(pv_ordinary_annuity(100, 0.08, 1), 100 / 1.08, rtol=1e-12)
    assert np.isclose(fv_ordinary_annuity(100, 0.08, 1), 100.0, rtol=1e-12)
