"""Money-market yield conventions, matched to the CFA curriculum exactly.

The trap in money-market yields is not the algebra -- it is the conventions:
which base amount the return is measured against (face vs. purchase price),
which day-count the annualization uses (360 vs. 365), and whether compounding
is applied at all.  Get one of those wrong and every number is plausible but
off.  So the day counts are named constants (never a single shared
``DAYS_PER_YEAR``), and each function states its convention.

    bank discount yield   -- discount on FACE,  360-day year, simple
    holding period yield  -- gain on PRICE,     unannualized
    effective annual yield -- HPY annualized on 365, WITH compounding
    money-market yield    -- HPY annualized on 360, WITHOUT compounding
    bond-equivalent yield -- twice the semiannual effective rate (nominal)

Identities the test suite pins (for a zero-coupon bill, p1 == face, d1 = 0):

    money_market_yield(holding_period_yield(p0, face), t)
        == money_market_yield_from_bdy(bank_discount_yield(face, p0, t), t)
    hpy_from_eay(effective_annual_yield(hpy, t), t) == hpy
    hpy_from_mmy(money_market_yield(hpy, t), t)     == hpy
    (1 + bond_equivalent_yield_from_eay(eay)/2)^2 - 1 == eay
"""
from __future__ import annotations

import math

DAYS_360: int = 360
DAYS_365: int = 365


# ---------------------------------------------------------------------------
#  Bank discount yield + holding period yield
# ---------------------------------------------------------------------------

def bank_discount_yield(face: float, price: float, t: int) -> float:
    """Bank discount yield (T-bill quoting convention).

    Annualizes the dollar discount ``D = face - price`` as a fraction of
    FACE on a 360-day year, with no compounding:
    ``r_BD = (D/face)*(360/t)``."""
    d = face - price
    return (d / face) * (DAYS_360 / t)


def holding_period_yield(p0: float, p1: float, d1: float = 0.0) -> float:
    """Holding-period yield: the unannualized return on the PURCHASE price.

    ``HPY = (p1 - p0 + d1)/p0``, where ``d1`` is any interim cash (e.g. a
    coupon) received over the period."""
    return (p1 - p0 + d1) / p0


# ---------------------------------------------------------------------------
#  Effective annual yield (365, compounded) + inverse
# ---------------------------------------------------------------------------

def effective_annual_yield(hpy: float, t: int) -> float:
    """Effective annual yield: HPY annualized on a 365-day year WITH
    compounding.

    ``EAY = (1 + HPY)^(365/t) - 1``, via ``expm1``/``log1p`` so the
    EAY<->HPY round trip stays tight despite the ``365/t`` leverage."""
    return math.expm1((DAYS_365 / t) * math.log1p(hpy))


def hpy_from_eay(eay: float, t: int) -> float:
    """Recover the ``t``-day HPY from an effective annual yield; the inverse of
    :func:`effective_annual_yield`:  ``HPY = (1 + EAY)^(t/365) - 1``."""
    return math.expm1((t / DAYS_365) * math.log1p(eay))


# ---------------------------------------------------------------------------
#  Money-market / CD-equivalent yield (360, simple) + inverse + BDY form
# ---------------------------------------------------------------------------

def money_market_yield(hpy: float, t: int) -> float:
    """Money-market (CD-equivalent) yield from HPY: annualized on a 360-day
    year WITHOUT compounding.  ``R_MM = HPY*(360/t)``.  Primary definition."""
    return hpy * (DAYS_360 / t)


def money_market_yield_from_bdy(r_bd: float, t: int) -> float:
    """Money-market yield expressed from the bank discount yield:
    ``R_MM = 360*r_BD/(360 - t*r_BD)``.

    Algebraically equal to :func:`money_market_yield` for a zero-coupon bill
    (where ``p1 == face`` and ``d1 = 0``)."""
    denom = DAYS_360 - t * r_bd
    if denom <= 0.0:
        raise ValueError("R_MM requires 360 - t*r_BD > 0 (positive purchase price)")
    return DAYS_360 * r_bd / denom


def hpy_from_mmy(r_mm: float, t: int) -> float:
    """Recover the ``t``-day HPY from a money-market yield; the inverse of
    :func:`money_market_yield`:  ``HPY = R_MM*(t/360)``."""
    return r_mm * (t / DAYS_360)


# ---------------------------------------------------------------------------
#  Bond-equivalent yield
# ---------------------------------------------------------------------------

def bond_equivalent_yield_from_eay(eay: float) -> float:
    """Canonical bond-equivalent yield: twice the semiannual effective rate
    implied by the EAY.

    ``BEY = 2*((1 + EAY)^(1/2) - 1)``.  This is a NOMINAL (semiannual-bond-
    basis) doubling, not itself an effective annual rate -- do not feed it back
    through an EAR conversion."""
    return 2.0 * math.expm1(0.5 * math.log1p(eay))


def bond_equivalent_yield_from_hpy(hpy: float, periods_per_half_year: float) -> float:
    """Bond-equivalent yield via the compound-up route (CFA Ex 3-9).

    Compound a sub-period ``hpy`` up to a semiannual effective rate, then
    double:  ``BEY = 2*((1 + hpy)^pph - 1)``, where ``pph`` is how many
    holding periods fit in six months (e.g. ``2`` for a 3-month HPY)."""
    return 2.0 * math.expm1(periods_per_half_year * math.log1p(hpy))
