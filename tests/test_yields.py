"""Money-market yields: the two R_MM expressions agree, the 360/365 round-trips
invert, the discount-instrument ordering holds, and the CFA golden vectors pin
absolute correctness."""
from __future__ import annotations

import numpy as np
import pytest

from tvm import (
    bank_discount_yield,
    bond_equivalent_yield_from_eay,
    bond_equivalent_yield_from_hpy,
    effective_annual_yield,
    holding_period_yield,
    hpy_from_eay,
    hpy_from_mmy,
    money_market_yield,
    money_market_yield_from_bdy,
)


# ----- the two R_MM expressions are algebraically equal ---------------------

def test_rmm_two_expressions_equal_golden():
    face, p0, t = 100_000.0, 99_500.0, 90
    via_hpy = money_market_yield(holding_period_yield(p0, face), t)
    via_bdy = money_market_yield_from_bdy(bank_discount_yield(face, p0, t), t)
    assert np.isclose(via_hpy, via_bdy, rtol=1e-12)
    assert np.isclose(via_hpy, 0.020100502512562814, rtol=1e-12)


def test_rmm_two_expressions_equal_property():
    rng = np.random.default_rng(0)
    face = 100_000.0
    for _ in range(500):
        p0 = face * rng.uniform(0.5, 0.999)      # bound p0/face away from 0
        t = int(rng.integers(30, 360))
        via_hpy = money_market_yield(holding_period_yield(p0, face), t)
        via_bdy = money_market_yield_from_bdy(bank_discount_yield(face, p0, t), t)
        assert np.isclose(via_hpy, via_bdy, rtol=1e-9)


# ----- 365-basis (EAY) and 360-basis (MMY) round-trips ---------------------

def test_eay_hpy_round_trip_365():
    assert np.isclose(effective_annual_yield(0.023, 240),
                      0.03518791411220712, rtol=1e-12)
    rng = np.random.default_rng(1)
    for _ in range(500):
        hpy = rng.uniform(-0.05, 0.30)
        t = int(rng.integers(1, 366))
        assert np.isclose(hpy_from_eay(effective_annual_yield(hpy, t), t),
                          hpy, rtol=1e-9, atol=1e-12)


def test_mmy_hpy_round_trip_360():
    hpy, t = 0.005025125628140704, 90
    assert np.isclose(hpy_from_mmy(money_market_yield(hpy, t), t), hpy, rtol=1e-12)


def test_mmy_from_bdy_rejects_nonpositive_price():
    with pytest.raises(ValueError):
        money_market_yield_from_bdy(1.0, 360)     # 360 - t*r_BD == 0


# ----- discount-instrument yield ordering ----------------------------------

def test_yield_ordering_discount_instrument():
    face, p0, t = 100_000.0, 98_000.0, 95
    r_bd = bank_discount_yield(face, p0, t)
    hpy = holding_period_yield(p0, face)
    r_mm = money_market_yield(hpy, t)
    eay = effective_annual_yield(hpy, t)
    assert r_bd < r_mm < eay


# ----- canonical BEY inverts the semiannual-bond basis ---------------------

def test_bey_eay_semiannual_inverse():
    eay = 0.07
    bey = bond_equivalent_yield_from_eay(eay)
    assert np.isclose((1 + bey / 2) ** 2 - 1, eay, rtol=1e-12)
    assert np.isclose(bey, 0.06881608655772009, rtol=1e-12)


# ----- CFA golden vectors ---------------------------------------------------

def test_golden_bdy():
    assert np.isclose(bank_discount_yield(1000, 960, 240), 0.06, atol=5e-5)
    assert np.isclose(bank_discount_yield(100_000, 98_000, 95),
                      0.07578947368421052, rtol=1e-12)


def test_golden_hpy():
    assert holding_period_yield(960, 1000, 0) == 0.041666666666666664


def test_golden_eay():
    assert np.isclose(effective_annual_yield(0.023, 240),
                      0.03518791411220712, rtol=1e-12)
    assert np.isclose(hpy_from_eay(0.018, 240),
                      0.011799427574088472, rtol=1e-12)


def test_golden_rmm():
    hpy = holding_period_yield(99_500, 100_000, 0)
    assert np.isclose(hpy, 0.005025125628140704, rtol=1e-12)
    assert np.isclose(money_market_yield(hpy, 90), 0.020100502512562814, rtol=1e-12)
    assert np.isclose(money_market_yield_from_bdy(0.05, 240),
                      0.05172413793103448, rtol=1e-12)
    assert np.isclose(hpy_from_mmy(0.052, 180), 0.026, rtol=1e-12)
    assert np.isclose(effective_annual_yield(0.026, 180),
                      0.0534268182149209, rtol=1e-12)


def test_golden_bey():
    assert np.isclose(bond_equivalent_yield_from_eay(0.07),
                      0.06881608655772009, atol=5e-5)
    # CFA Ex 3-9: 3-month HPY 3% -> 12.18% (compute exact, compare with atol)
    assert np.isclose(bond_equivalent_yield_from_hpy(0.03, 2), 0.1218, atol=5e-5)
