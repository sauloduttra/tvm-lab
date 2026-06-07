"""Discounted-cash-flow applications: NPV, IRR, and the two return measures.

Cash flows are an index-dated vector ``cashflows[t]`` for ``t = 0..N`` with the
outlay at ``t = 0``.  NPV is the spine; IRR is the rate that drives NPV to
zero, found by a bracketed root solve and -- this is the careful part --
verified on the NPV *residual*, never on the rate itself.  The money-weighted
return is exactly that IRR; the time-weighted return is the geometric link of
sub-period holding returns.

IRR is defined only for conventional flows (a single sign change); multiple
sign changes admit multiple roots, so those raise rather than return a
silently-arbitrary one.

Identities the test suite pins:

    npv(r, cfs)            == sum_{t} cfs[t]/(1+r)^t
    npv(r, [c0, c1])       == c0 + c1/(1+r)
    abs(npv(irr(cfs), cfs)) < 1e-10 * max(1, sum|cfs|)      (residual at the root)
    money_weighted_return(cfs) == irr(cfs)                  (same value)
    (1 + time_weighted_return(h))^k == prod_i (1 + h_i)
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
#  Net present value (+ analytic derivative)
# ---------------------------------------------------------------------------

def npv(rate: float, cashflows: Sequence[float]) -> float:
    """Net present value of index-dated cash flows.

    ``NPV = sum_{t=0..N} cashflows[t]/(1+rate)^t`` (``cashflows[0]`` is the
    t=0 outlay, discounted by ``(1+rate)^0 = 1``)."""
    return sum(cf / (1.0 + rate) ** t for t, cf in enumerate(cashflows))


def npv_derivative(rate: float, cashflows: Sequence[float]) -> float:
    """Analytic derivative ``d(NPV)/d(rate)``.

    ``= sum_{t} -t*cashflows[t]/(1+rate)^(t+1)``.  Strictly negative for a
    conventional project, which is why NPV is monotone decreasing in the
    discount rate."""
    return sum(-t * cf / (1.0 + rate) ** (t + 1) for t, cf in enumerate(cashflows))


# ---------------------------------------------------------------------------
#  Internal rate of return
# ---------------------------------------------------------------------------

def _sign_changes(cashflows: Sequence[float]) -> int:
    """Number of sign changes in the cash-flow sequence (zeros ignored)."""
    signs = [1 if cf > 0 else -1 for cf in cashflows if cf != 0.0]
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


def irr(cashflows: Sequence[float],
        bracket: tuple[float, float] = (-0.9999, 10.0)) -> float:
    """Internal rate of return: the rate making :func:`npv` zero.

    Restricted to conventional flows (exactly one sign change), where the root
    is unique.  Solved by Brent's method on a sign-checked ``bracket``; raises
    ``ValueError`` for non-conventional flows or if ``bracket`` does not
    straddle a root."""
    changes = _sign_changes(cashflows)
    if changes != 1:
        raise ValueError(
            f"irr is defined for conventional flows (one sign change); got {changes}")
    lo, hi = bracket
    f_lo, f_hi = npv(lo, cashflows), npv(hi, cashflows)
    if f_lo * f_hi > 0.0:
        raise ValueError("bracket does not straddle a sign change of NPV")
    return float(brentq(lambda r: npv(r, cashflows), lo, hi, xtol=1e-14, rtol=1e-15))


def money_weighted_return(cashflows: Sequence[float]) -> float:
    """Money-weighted rate of return -- the IRR of the dated cash flows.

    A thin wrapper over :func:`irr` (no second solver), so it returns the same
    value the IRR does."""
    return irr(cashflows)


def time_weighted_return(period_hpys: Sequence[float]) -> float:
    """Time-weighted return: geometrically link ``k`` sub-period holding-period
    returns, then take the ``k``-th root.

    ``TWR = (prod_i (1 + h_i))^(1/k) - 1``.  Free of the cash-flow timing that
    money-weighted return is sensitive to."""
    k = len(period_hpys)
    if k == 0:
        raise ValueError("need at least one sub-period return")
    if any(1.0 + h <= 0.0 for h in period_hpys):
        raise ValueError("each sub-period return must exceed -100% (1 + h_i > 0)")
    growth = np.prod([1.0 + h for h in period_hpys])
    return float(growth ** (1.0 / k) - 1.0)


def npv_profile(cashflows: Sequence[float], rates: Sequence[float]) -> np.ndarray:
    """NPV across a grid of discount rates (for the monotonicity profile)."""
    return np.array([npv(r, cashflows) for r in rates], dtype=float)
