"""Rate conversions: discrete<->continuous round-trips, EAR-preserving
re-quoting, and the effective-per-period resolver."""
from __future__ import annotations

import numpy as np

from tvm import (
    RateQuote,
    continuous_to_discrete,
    convert_compounding,
    discrete_to_continuous,
    ear,
    effective_per_period,
)


# ----- discrete <-> continuous are exact inverses --------------------------

def test_discrete_continuous_round_trip_golden():
    r_c = discrete_to_continuous(0.10, 4)
    assert np.isclose(continuous_to_discrete(r_c, 4), 0.10, rtol=1e-12)
    # exp(r_c) - 1 == EAR
    assert np.isclose(np.expm1(r_c), ear(0.10, 4), rtol=1e-12)
    assert np.isclose(ear(0.10, 4), 0.103812890625, rtol=1e-12)


def test_discrete_continuous_round_trip_sweep():
    for r_s in (0.005, 0.05, 0.30):
        for m in (1, 2, 12, 365):
            r_c = discrete_to_continuous(r_s, m)
            assert np.isclose(continuous_to_discrete(r_c, m), r_s, rtol=1e-9)


# ----- convert_compounding preserves the effective annual rate -------------

def test_convert_compounding_ear_preserving_golden():
    r_to = convert_compounding(0.12, 12, 4)
    assert np.isclose(ear(r_to, 4), ear(0.12, 12), rtol=1e-12)


def test_convert_compounding_identity_when_equal():
    # bit-exact early return
    assert convert_compounding(0.0837, 12, 12) == 0.0837


def test_convert_compounding_ear_preserving_grid():
    for r_s in (0.02, 0.09, 0.18):
        for m_from in (1, 2, 4, 12):
            for m_to in (1, 2, 4, 12, 52):
                r_to = convert_compounding(r_s, m_from, m_to)
                assert np.isclose(ear(r_to, m_to), ear(r_s, m_from), rtol=1e-12)


# ----- effective_per_period -------------------------------------------------

def test_effective_per_period_reduces_when_ppy_equals_m():
    # algebraically r_s/m; not bit-exact, so rtol (not ==)
    assert np.isclose(effective_per_period(0.12, 12, 12), 0.12 / 12, rtol=1e-15)


def test_effective_per_period_compounds_back_to_ear():
    for r_s in (0.03, 0.12, 0.25):
        for m in (2, 4, 12):
            for ppy in (1, 2, 4, 12):
                epp = effective_per_period(r_s, m, ppy)
                assert np.isclose((1.0 + epp) ** ppy - 1.0, ear(r_s, m), rtol=1e-10)


def test_effective_per_period_golden():
    assert np.isclose(effective_per_period(0.12, 12, 4), 0.030301000000000133,
                      rtol=1e-10)


# ----- RateQuote ------------------------------------------------------------

def test_ratequote_effective_matches_ear():
    q = RateQuote(stated=0.10, m=4)
    assert np.isclose(q.effective, ear(0.10, 4), rtol=1e-12)
