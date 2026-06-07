"""Annuities, perpetuities, and their growing variants -- in closed form.

Each closed form here is the sum of a finite (or infinite) geometric series.
The library ships the closed form; the test suite ships an independent oracle
(:func:`_brute_force_pv` / :func:`_brute_force_fv`, a literal term-by-term
sum) and pins the two together.  That is the whole point of the lab: the
closed form is trusted because it equals the brute-force sum, not because it
matches another library.

The two removable singularities -- the level annuity as ``r -> 0`` and the
growing annuity as ``g -> r`` -- are guarded with their analytic limits
(``N*A`` and ``N*A/(1+r)`` respectively), so the functions are continuous
through the points where the naive ratio is 0/0.

Identities the test suite pins:

    pv_ordinary_annuity(a, r, N) == sum_{k=1..N} a/(1+r)^k
    fv_ordinary_annuity(a, r, N) == sum_{k=1..N} a*(1+r)^(N-k)
    pv_annuity_due(a, r, N)      == pv_ordinary_annuity(a, r, N)*(1+r)
    fv_ordinary_annuity(a, r, N) == pv_ordinary_annuity(a, r, N)*(1+r)^N
    pv_ordinary_annuity(a, r, N) -> pv_perpetuity(a, r) = a/r   as N -> inf
    pv_ordinary_annuity(a, 0, N) == N*a                          (r -> 0 limit)
    pv_growing_annuity(a, r, r, N) == N*a/(1+r)                  (g -> r limit)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


# ---------------------------------------------------------------------------
#  Level annuities (ordinary + due) and perpetuity
# ---------------------------------------------------------------------------

def pv_ordinary_annuity(a: float, r: float, n: int) -> float:
    """Present value of an ordinary annuity (payments at period END).

    ``PV = a*(1 - (1+r)^-N)/r``.  The ``r == 0`` branch returns the
    removable-singularity limit ``N*a``."""
    if r == 0.0:
        return n * a
    return a * (1.0 - (1.0 + r) ** (-n)) / r


def fv_ordinary_annuity(a: float, r: float, n: int) -> float:
    """Future value of an ordinary annuity (payments at period END).

    ``FV = a*((1+r)^N - 1)/r``.  The ``r == 0`` branch returns ``N*a``."""
    if r == 0.0:
        return n * a
    return a * ((1.0 + r) ** n - 1.0) / r


def pv_annuity_due(a: float, r: float, n: int) -> float:
    """Present value of an annuity-due (payments at period START).

    Each cash flow lands one period earlier than the ordinary annuity, so
    ``PV_due = pv_ordinary_annuity(a, r, N)*(1+r)``."""
    return pv_ordinary_annuity(a, r, n) * (1.0 + r)


def fv_annuity_due(a: float, r: float, n: int) -> float:
    """Future value of an annuity-due (payments at period START):
    ``FV_due = fv_ordinary_annuity(a, r, N)*(1+r)``."""
    return fv_ordinary_annuity(a, r, n) * (1.0 + r)


def pv_perpetuity(a: float, r: float) -> float:
    """Present value of a level perpetuity: ``PV = a/r``.

    The ``N -> inf`` limit of :func:`pv_ordinary_annuity`.  Requires
    ``r > 0`` (otherwise the sum diverges)."""
    if r <= 0.0:
        raise ValueError("perpetuity requires r > 0")
    return a / r


# ---------------------------------------------------------------------------
#  Growing annuity / perpetuity
# ---------------------------------------------------------------------------

def pv_growing_annuity(a: float, r: float, g: float, n: int) -> float:
    """Present value of an annuity whose first payment ``a`` grows at rate
    ``g`` for ``N`` payments.

    ``PV = a/(r-g)*(1 - ((1+g)/(1+r))^N)``.  The ``g == r`` branch returns the
    removable-singularity limit ``N*a/(1+r)``."""
    if g == r:
        return n * a / (1.0 + r)
    return a / (r - g) * (1.0 - ((1.0 + g) / (1.0 + r)) ** n)


def pv_growing_perpetuity(a: float, r: float, g: float) -> float:
    """Present value of a growing perpetuity (Gordon form): ``PV = a/(r-g)``.

    The ``N -> inf`` limit of :func:`pv_growing_annuity`; requires ``r > g``
    (otherwise the sum diverges)."""
    if r <= g:
        raise ValueError("growing perpetuity requires r > g")
    return a / (r - g)


# ---------------------------------------------------------------------------
#  Amortizing-loan payment (inverse of pv_ordinary_annuity)
# ---------------------------------------------------------------------------

def annuity_payment(pv: float, r: float, n: int) -> float:
    """Level payment whose ordinary-annuity PV equals ``pv``.

    The exact inverse of :func:`pv_ordinary_annuity`:
    ``A = pv*r/(1 - (1+r)^-N)``; the ``r == 0`` branch returns ``pv/N``."""
    if r == 0.0:
        return pv / n
    return pv * r / (1.0 - (1.0 + r) ** (-n))


# ---------------------------------------------------------------------------
#  Independent brute-force oracles (used by the tests, not the library spine)
# ---------------------------------------------------------------------------

def _brute_force_pv(cashflows: Sequence[float], r: float) -> float:
    """Term-by-term discounted sum of ``cashflows`` indexed t = 1..len:
    ``PV = sum_k cashflows[k-1]/(1+r)^k``."""
    return sum(cf / (1.0 + r) ** k for k, cf in enumerate(cashflows, start=1))


def _brute_force_fv(cashflows: Sequence[float], r: float) -> float:
    """Term-by-term compounded sum of ``cashflows`` indexed t = 1..len, valued
    at t = len:  ``FV = sum_k cashflows[k-1]*(1+r)^(len-k)``."""
    n = len(cashflows)
    return sum(cf * (1.0 + r) ** (n - k) for k, cf in enumerate(cashflows, start=1))


@dataclass(frozen=True)
class AnnuitySchedule:
    """An explicit list of payments at a fixed per-period rate.

    The independent reference object: :meth:`pv` and :meth:`fv` are the literal
    geometric sums the closed-form annuity functions must reproduce."""
    payments: tuple[float, ...]
    rate: float

    @classmethod
    def level(cls, a: float, r: float, n: int) -> "AnnuitySchedule":
        return cls(tuple([a] * n), r)

    def pv(self) -> float:
        return _brute_force_pv(self.payments, self.rate)

    def fv(self) -> float:
        return _brute_force_fv(self.payments, self.rate)
