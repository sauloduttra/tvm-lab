"""DCF: NPV definition + monotonicity, IRR as the NPV root (residual-checked),
money-weighted == IRR, and the time-weighted geometric link."""
from __future__ import annotations

import math

import numpy as np
import pytest

from tvm import (
    irr,
    money_weighted_return,
    npv,
    npv_derivative,
    npv_profile,
    time_weighted_return,
)


# ----- NPV definition + 2-term reduction -----------------------------------

def test_npv_equals_explicit_sum_and_n1():
    assert np.isclose(npv(0.05, [-100, 60, 60]), 11.564625850340128, rtol=1e-12)
    # [c0, c1] reduces to c0 + c1/(1+r)
    for r in (0.0, 0.07, 0.5):
        assert np.isclose(npv(r, [-100, 110]), -100 + 110 / (1 + r), rtol=1e-12)
    # at the IRR the residual is ~0: use ABSOLUTE tolerance, never == 0
    assert abs(npv(0.10, [-100, 110])) < 1e-12


# ----- NPV strictly decreasing in the discount rate ------------------------

def test_npv_monotone_decreasing():
    cfs = [-10, 3, 4.8, 5.5]
    rates = [0.0, 0.05, 0.10, 0.20, 0.50]
    prof = npv_profile(cfs, rates)
    assert all(a > b for a, b in zip(prof, prof[1:]))
    assert npv_derivative(0.10, cfs) < 0.0


def test_npv_derivative_value_matches_finite_difference():
    """Pin the analytic derivative against an independent central difference
    and its golden value (not just the sign)."""
    cfs = [-10, 3, 4.8, 5.5]
    h = 1e-6
    fd = (npv(0.10 + h, cfs) - npv(0.10 - h, cfs)) / (2 * h)
    assert np.isclose(npv_derivative(0.10, cfs), fd, rtol=1e-5)
    assert np.isclose(npv_derivative(0.10, cfs), -20.961682945154017, rtol=1e-12)


# ----- IRR is the NPV root (residual checked, scale-aware) ------------------

def test_irr_residual_is_zero():
    for cfs in ([-10, 3, 4.8, 5.5], [-100, 110], [-500, 100, 100, 100, 100, 200]):
        r = irr(cfs)
        scale = max(1.0, sum(abs(c) for c in cfs))
        assert abs(npv(r, cfs)) < 1e-10 * scale


def test_irr_golden():
    assert np.isclose(irr([-10, 3, 4.8, 5.5]), 0.1420196232494607, rtol=1e-9)
    assert np.isclose(irr([-100, 110]), 0.10, rtol=1e-9)


def test_irr_rejects_non_conventional():
    with pytest.raises(ValueError):
        irr([-100, 230, -132])          # two sign changes


# ----- money-weighted return is exactly the IRR ----------------------------

def test_mwr_equals_irr():
    cfs = [-50, -59, 132]
    assert money_weighted_return(cfs) == irr(cfs)
    analytic = 264.0 / (59.0 + math.sqrt(29881.0)) - 1.0   # closed-form root
    assert np.isclose(money_weighted_return(cfs), analytic, rtol=1e-9)


# ----- time-weighted return: geometric link --------------------------------

def test_twr_geometric_link():
    h = [0.22, 0.10]
    twr = time_weighted_return(h)
    assert np.isclose((1 + twr) ** 2, 1.22 * 1.10, rtol=1e-12)
    assert np.isclose(twr, 0.15844723660596638, rtol=1e-12)
    # single sub-period -> identity
    assert np.isclose(time_weighted_return([0.137]), 0.137, rtol=1e-12)


def test_twr_rejects_returns_below_minus_100():
    with pytest.raises(ValueError):
        time_weighted_return([-1.5, 0.1])     # 1 + h <= 0 is meaningless


def test_twr_equals_mwr_without_interim_flows():
    # lump sum: buy 1 unit at 100, worth 121 a year later
    twr = time_weighted_return([0.21])
    mwr = money_weighted_return([-100, 121])
    assert np.isclose(twr, mwr, rtol=1e-12)


def test_twr_diverges_from_mwr_with_interim_flows():
    # +20% then +5%, with a contribution before the weak period
    twr = time_weighted_return([0.20, 0.05])
    mwr = money_weighted_return([-100, -100, 231])   # per-period IRR
    assert abs(twr - mwr) > 1e-6


# ----- golden vectors (CFA worked examples) --------------------------------

def test_golden_twr():
    assert np.isclose(time_weighted_return([0.22, 0.10]),
                      0.15844723660596638, rtol=1e-12)


def test_golden_npv():
    assert np.isclose(npv(0.10, [-10, 3, 4.8, 5.5]),
                      0.8264462809917332, atol=5e-6)


def test_golden_mwr():
    assert np.isclose(money_weighted_return([-50, -59, 132]), 0.1386121600868137,
                      rtol=1e-9)
