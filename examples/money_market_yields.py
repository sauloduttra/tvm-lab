"""The money-market yield web for one T-bill: BDY, HPY, EAY, MMY, BEY, and how
they convert into one another (360 vs 365, face vs price).

    PYTHONPATH=. python examples/money_market_yields.py
"""
from __future__ import annotations

from tvm import (
    bank_discount_yield,
    bond_equivalent_yield_from_eay,
    effective_annual_yield,
    holding_period_yield,
    money_market_yield,
    money_market_yield_from_bdy,
)

FACE, PRICE, T = 100_000.0, 98_000.0, 95   # CFA Reading 6, Example 3-2 setup

print(f"T-bill: face={FACE:,.0f}, price={PRICE:,.0f}, {T} days to maturity\n")

r_bd = bank_discount_yield(FACE, PRICE, T)
hpy = holding_period_yield(PRICE, FACE)
r_mm = money_market_yield(hpy, T)
r_mm_via_bdy = money_market_yield_from_bdy(r_bd, T)
eay = effective_annual_yield(hpy, T)
bey = bond_equivalent_yield_from_eay(eay)

print(f"  bank discount yield (face, 360, simple)   r_BD = {r_bd:.6%}")
print(f"  holding period yield (price, unannualized) HPY = {hpy:.6%}")
print(f"  money-market yield   (price, 360, simple)  R_MM = {r_mm:.6%}")
print(f"    same via the BDY formula                      = {r_mm_via_bdy:.6%}")
print(f"  effective annual yield (price, 365, comp.)  EAY = {eay:.6%}")
print(f"  bond-equivalent yield (semiannual basis)    BEY = {bey:.6%}")

print(f"\n  ordering for a discount instrument:  r_BD < R_MM < EAY")
print(f"    {r_bd:.4%} < {r_mm:.4%} < {eay:.4%}  ->  "
      f"{r_bd < r_mm < eay}")
print(f"  R_MM via HPY vs via BDY agree:  {abs(r_mm - r_mm_via_bdy):.2e}")
