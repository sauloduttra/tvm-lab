"""Single-sum time value of money: the atomic layer.

Everything in this lab is built from one definition, ``FV = PV*(1+r)^n``, and
its rearrangements.  This module is that spine: discrete single-sum value,
m-periodic compounding, the continuous limit, effective-rate conversions, and
the two solved inverses (for n and for r).

Where small rates or large compounding frequencies would lose precision in a
naive ``(1+x)**p - 1``, the stable pair ``expm1``/``log1p`` is used instead --
algebraically identical, but accurate to the last ulp.

Identities the test suite pins (exact arithmetic; floating point to rtol~1e-12):

    present_value(future_value(pv, r, n), r, n)          == pv
    future_value_periodic(pv, r_s, m, N)                 == future_value(pv, r_s/m, m*N)
    ear(r_s, m)                                          == (1 + r_s/m)**m - 1
    stated_from_ear(ear(r_s, m), m)                      == r_s
    (1 + r_s/m)**(m*t)  ->  exp(r_s*t)                    as m -> inf
"""
from __future__ import annotations

import math


# ---------------------------------------------------------------------------
#  Single-sum present / future value
# ---------------------------------------------------------------------------

def future_value(pv: float, r: float, n: float) -> float:
    """Future value of a single present amount: ``FV = pv*(1+r)^n``.

    ``r`` is the per-period rate and ``n`` the number of periods (may be
    fractional).  Requires ``1 + r > 0``."""
    if 1.0 + r <= 0.0:
        raise ValueError("require 1 + r > 0")
    return pv * (1.0 + r) ** n


def present_value(fv: float, r: float, n: float) -> float:
    """Present value of a single future amount: ``PV = fv/(1+r)^n``.

    The exact algebraic inverse of :func:`future_value` (same ``(1+r)^n``
    factor), so ``present_value(future_value(pv, r, n), r, n) == pv`` up to one
    ulp of rounding."""
    if 1.0 + r <= 0.0:
        raise ValueError("require 1 + r > 0")
    return fv / (1.0 + r) ** n


def future_value_periodic(pv: float, r_s: float, m: int, n_years: float) -> float:
    """Future value with ``m`` compounding periods/yr at nominal rate ``r_s``.

    ``FV = pv*(1 + r_s/m)^(m*n_years)``.  Computed via :func:`future_value`
    with the rescaled rate ``r_s/m`` and exponent ``m*n_years`` so that the
    periodic and single-sum routines agree bit-for-bit."""
    return future_value(pv, r_s / m, m * n_years)


def present_value_periodic(fv: float, r_s: float, m: int, n_years: float) -> float:
    """Present value with ``m`` periods/yr; exact inverse of
    :func:`future_value_periodic`."""
    return present_value(fv, r_s / m, m * n_years)


def future_value_continuous(pv: float, r_s: float, t: float) -> float:
    """Future value under continuous compounding: ``FV = pv*e^(r_s*t)``.

    The ``m -> inf`` limit of :func:`future_value_periodic`."""
    return pv * math.exp(r_s * t)


def present_value_continuous(fv: float, r_s: float, t: float) -> float:
    """Present value under continuous compounding: ``PV = fv*e^(-r_s*t)``;
    the inverse of :func:`future_value_continuous`."""
    return fv * math.exp(-r_s * t)


# ---------------------------------------------------------------------------
#  Effective annual rate and its inverse
# ---------------------------------------------------------------------------

def periodic_rate(r_s: float, m: int) -> float:
    """Per-period rate from a nominal annual rate compounded m times/yr."""
    return r_s / m


def ear(r_s: float, m: int) -> float:
    """Effective annual rate of a nominal rate ``r_s`` compounded m times/yr.

    ``EAR = (1 + r_s/m)^m - 1``, evaluated as ``expm1(m*log1p(r_s/m))`` so the
    answer stays accurate for small rates and large ``m``."""
    return math.expm1(m * math.log1p(r_s / m))


def ear_continuous(r_s: float) -> float:
    """Effective annual rate under continuous compounding: ``e^(r_s) - 1``;
    the ``m -> inf`` limit of :func:`ear`.  Evaluated as ``expm1(r_s)``."""
    return math.expm1(r_s)


def stated_from_ear(ear_val: float, m: int) -> float:
    """Recover the nominal annual rate compounded m times/yr from an EAR.

    The exact inverse of :func:`ear`:
    ``r_s = m*((1 + EAR)^(1/m) - 1) = m*expm1(log1p(EAR)/m)``."""
    return m * math.expm1(math.log1p(ear_val) / m)


# ---------------------------------------------------------------------------
#  Solved inverses (for the number of periods and for the rate)
# ---------------------------------------------------------------------------

def n_periods(pv: float, fv: float, r: float) -> float:
    """Number of periods to grow ``pv`` into ``fv`` at per-period rate ``r``.

    Inverts ``FV = PV*(1+r)^n`` in ``n``:  ``n = ln(fv/pv) / ln(1+r)``."""
    if pv <= 0.0 or fv <= 0.0:
        raise ValueError("pv and fv must be positive")
    if r <= -1.0 or r == 0.0:
        raise ValueError("require r > -1 and r != 0")
    return math.log(fv / pv) / math.log1p(r)


def rate_from_pv_fv(pv: float, fv: float, n: float) -> float:
    """Per-period rate that grows ``pv`` into ``fv`` over ``n`` periods.

    Inverts ``FV = PV*(1+r)^n`` in ``r``:  ``r = (fv/pv)^(1/n) - 1``,
    evaluated as ``expm1(ln(fv/pv)/n)``."""
    if pv <= 0.0 or fv <= 0.0:
        raise ValueError("pv and fv must be positive")
    if n == 0.0:
        raise ValueError("require n != 0")
    return math.expm1(math.log(fv / pv) / n)
