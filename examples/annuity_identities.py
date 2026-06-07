"""The annuity closed forms equal their brute-force sums, and the due /
perpetuity / amortization relations hold.

    PYTHONPATH=. python examples/annuity_identities.py
"""
from __future__ import annotations

from tvm import (
    annuity_payment,
    fv_ordinary_annuity,
    pv_annuity_due,
    pv_ordinary_annuity,
    pv_perpetuity,
)
from tvm.annuities import _brute_force_fv, _brute_force_pv

A, R, N = 100.0, 0.08, 5

print(f"Level annuity: A={A}, r={R:.0%}, N={N}\n")
print(f"  PV closed form     = {pv_ordinary_annuity(A, R, N):.10f}")
print(f"  PV brute-force sum = {_brute_force_pv([A] * N, R):.10f}")
print(f"  FV closed form     = {fv_ordinary_annuity(A, R, N):.10f}")
print(f"  FV brute-force sum = {_brute_force_fv([A] * N, R):.10f}")

print(f"\n  annuity-due / ordinary = {pv_annuity_due(A, R, N) / pv_ordinary_annuity(A, R, N):.10f}"
      f"   (= 1 + r = {1 + R})")

print("\nPerpetuity as the N -> inf limit of the ordinary annuity (A=10, r=5%):")
for n in (10, 100, 1000, 10000):
    print(f"  N={n:>6}  PV_annuity = {pv_ordinary_annuity(10, 0.05, n):.8f}")
print(f"  N=  inf  PV_perpetuity = {pv_perpetuity(10, 0.05):.8f}")

print("\n30-year monthly mortgage on $200,000 at 0.5%/month:")
pmt = annuity_payment(200_000, 0.005, 360)
print(f"  payment        = {pmt:.6f}")
print(f"  PV of payments = {pv_ordinary_annuity(pmt, 0.005, 360):.6f}  (recovers principal)")
