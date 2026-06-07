"""Rate-convention algebra shared by the rest of the lab.

Nominal rates only mean something once you say how often they compound.  This
module is the single place that knows how to move a rate between conventions --
across compounding frequencies, between discrete and continuous, and into the
"effective per-period" rate that annuities and DCF actually consume -- so no
downstream module re-derives compounding on its own.

Every conversion preserves the effective annual rate, and is implemented with
``expm1``/``log1p`` so the EAR-preserving identities hold to rtol~1e-12 rather
than degrading on a naive ``(1+x)**p`` for large frequencies.

Identities the test suite pins:

    ear(convert_compounding(r_s, m_from, m_to), m_to) == ear(r_s, m_from)
    convert_compounding(r_s, m, m)                    == r_s        (exact)
    continuous_to_discrete(discrete_to_continuous(r_s, m), m) == r_s
    (1 + effective_per_period(r_s, m, ppy))**ppy - 1  == ear(r_s, m)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from tvm.core import ear


@dataclass(frozen=True)
class RateQuote:
    """A nominal rate together with its compounding frequency.

    ``effective`` is the effective annual rate it implies -- the canonical,
    convention-free number two quotes can be compared on."""
    stated: float
    m: int

    @property
    def effective(self) -> float:
        return ear(self.stated, self.m)


def convert_compounding(r_s: float, m_from: int, m_to: int) -> float:
    """Re-quote a nominal rate from ``m_from`` to ``m_to`` compounding/yr,
    holding the effective annual rate fixed.

    ``r_to = m_to*((1 + r_s/m_from)^(m_from/m_to) - 1)``.  Returns ``r_s``
    unchanged (bit-exact) when ``m_from == m_to``; otherwise evaluated with
    ``expm1``/``log1p`` so ``ear(r_to, m_to) == ear(r_s, m_from)``."""
    if m_from == m_to:
        return r_s
    return m_to * math.expm1((m_from / m_to) * math.log1p(r_s / m_from))


def discrete_to_continuous(r_s: float, m: int) -> float:
    """Continuously compounded rate equivalent to ``r_s`` compounded m times/yr.

    ``r_c = m*ln(1 + r_s/m) = ln(1 + EAR)``."""
    return m * math.log1p(r_s / m)


def continuous_to_discrete(r_c: float, m: int) -> float:
    """Nominal rate compounded m times/yr equivalent to a continuous rate
    ``r_c``; the inverse of :func:`discrete_to_continuous`:
    ``r_s = m*(e^(r_c/m) - 1)``."""
    return m * math.expm1(r_c / m)


def effective_per_period(r_s: float, m: int, periods_per_year: int) -> float:
    """Effective rate over one cash-flow period.

    When cash flows arrive ``periods_per_year`` times a year but the rate is
    quoted nominal at ``m`` compounding/yr, this is the EAR-preserving rate to
    feed an annuity/DCF:
    ``r_period = (1 + r_s/m)^(m/periods_per_year) - 1``.
    Reduces (algebraically) to ``r_s/m`` when ``periods_per_year == m``."""
    return math.expm1((m / periods_per_year) * math.log1p(r_s / m))
