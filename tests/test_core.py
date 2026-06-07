"""Core single-sum TVM: round-trips, the periodic<->single-sum bridge, the
continuous-compounding limit, EAR, and the solved inverses."""
from __future__ import annotations

import numpy as np
import pytest

from tvm import (
    ear,
    ear_continuous,
    future_value,
    future_value_continuous,
    future_value_periodic,
    n_periods,
    present_value,
    present_value_continuous,
    present_value_periodic,
    rate_from_pv_fv,
    stated_from_ear,
)


# ----- PV / FV are exact algebraic inverses (rtol, NOT bit-exact) ----------

def test_pv_fv_round_trip():
    """present_value(future_value(pv)) == pv; ~1 ulp, so rtol not ==."""
    for r in (-0.5, 0.0, 0.13, 0.99):
        for n in (0.0, 1.0, 50.0):
            pv = 1234.5
            assert np.isclose(present_value(future_value(pv, r, n), r, n), pv,
                              rtol=1e-12, atol=0.0)


def test_pv_fv_golden():
    assert np.isclose(future_value(1000, 0.07, 30), 7612.255042662042, rtol=1e-12)
    assert np.isclose(present_value(7612.255042662042, 0.07, 30), 1000.0, rtol=1e-12)


# ----- periodic == single-sum with rescaled rate/exponent ------------------

def test_periodic_equals_single_sum():
    fvp = future_value_periodic(1000, 0.12, 12, 5)
    assert np.isclose(fvp, future_value(1000, 0.12 / 12, 12 * 5), rtol=1e-12)
    assert np.isclose(fvp, 1816.6966985640913, rtol=1e-12)


def test_periodic_pv_round_trip():
    pv = 5000.0
    fv = future_value_periodic(pv, 0.08, 4, 7)
    assert np.isclose(present_value_periodic(fv, 0.08, 4, 7), pv, rtol=1e-12)


# ----- continuous compounding is the m -> inf limit ------------------------

def test_continuous_compounding_value():
    assert np.isclose(future_value_continuous(1000, 0.06, 1),
                      1061.8365465453596, rtol=1e-12)


def test_continuous_pv_round_trip_and_golden():
    """present_value_continuous inverts future_value_continuous."""
    for r_s in (-0.5, 0.0, 0.06, 0.25):
        for t in (0.0, 1.0, 30.0):
            pv = 1234.5
            assert np.isclose(
                present_value_continuous(future_value_continuous(pv, r_s, t), r_s, t),
                pv, rtol=1e-12, atol=0.0)
    assert np.isclose(present_value_continuous(1061.8365465453596, 0.06, 1),
                      1000.0, rtol=1e-12)


def test_continuous_compounding_limit_rate():
    """Relative error of the m-periodic FV vs the continuous FV is
    r_s^2*t/(2m) to leading order: check the RATE at moderate m."""
    pv, r_s, t = 1000.0, 0.06, 1.0
    fv_cont = future_value_continuous(pv, r_s, t)
    for m in (100, 1000, 10000):
        actual = fv_cont - future_value_periodic(pv, r_s, m, t)
        predicted = fv_cont * r_s ** 2 * t / (2 * m)
        assert np.isclose(actual, predicted, rtol=3e-3)
    # error shrinks monotonically with m
    errs = [fv_cont - future_value_periodic(pv, r_s, m, t)
            for m in (100, 1000, 10000)]
    assert errs[0] > errs[1] > errs[2] > 0
    # loose high-m sanity bound (roundoff dominates the rate beyond ~1e5)
    assert abs(fv_cont - future_value_periodic(pv, r_s, 1_000_000, t)) < 3e-3


# ----- effective annual rate -----------------------------------------------

def test_ear_golden():
    assert np.isclose(ear(0.12, 12), 0.12682503013196977, rtol=1e-12)


def test_ear_continuous_value_and_limit():
    # independent decimal anchor (not a restatement of expm1(r_s))
    assert np.isclose(ear_continuous(0.06), 0.06183654654535847, rtol=1e-12)
    # ear(r_s, m) -> ear_continuous(r_s) as m grows (loose, FP-limited band)
    assert abs(ear(0.06, 1_000_000) - ear_continuous(0.06)) < 1e-6


def test_ear_stated_round_trip():
    assert np.isclose(stated_from_ear(ear(0.12, 12), 12), 0.12, rtol=1e-12)
    # general sweep
    for r_s in (0.01, 0.05, 0.20):
        for m in (1, 2, 4, 12, 365):
            assert np.isclose(stated_from_ear(ear(r_s, m), m), r_s, rtol=1e-12)


def test_ear_monotone_in_m():
    grid = [1, 2, 4, 12, 52, 365]
    vals = [ear(0.12, m) for m in grid]
    assert all(a < b for a, b in zip(vals, vals[1:]))   # strictly increasing
    assert vals[-1] < ear_continuous(0.12)              # bounded by continuous


# ----- solved inverses (n and r) -------------------------------------------

def test_rate_from_pv_fv_inverts_future_value():
    for r in (0.01, 0.07, 0.25):
        for n in (1.0, 10.0, 30.0):
            fv = future_value(1000, r, n)
            assert np.isclose(rate_from_pv_fv(1000, fv, n), r, rtol=1e-12)


def test_n_periods_inverts_future_value():
    for r in (0.03, 0.10):
        for n in (5.0, 40.0):
            fv = future_value(1000, r, n)
            assert np.isclose(n_periods(1000, fv, r), n, rtol=1e-12)


def test_invalid_rate_raises():
    with pytest.raises(ValueError):
        future_value(1000, -1.5, 3)
