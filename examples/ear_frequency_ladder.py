"""EAR climbs with compounding frequency and converges to the continuous limit.

    PYTHONPATH=. python examples/ear_frequency_ladder.py
"""
from __future__ import annotations

from tvm import ear, ear_continuous

R_S = 0.12

print(f"Nominal annual rate r_s = {R_S:.2%}\n")
print(f"{'m (periods/yr)':>16} {'EAR':>12} {'gap to cont.':>14}")
cont = ear_continuous(R_S)
for m in (1, 2, 4, 12, 52, 365, 8760, 1_000_000):
    e = ear(R_S, m)
    label = "1,000,000" if m == 1_000_000 else str(m)
    print(f"{label:>16} {e:>12.8f} {cont - e:>14.2e}")
print(f"{'continuous':>16} {cont:>12.8f} {0.0:>14.2e}")

print("\nMonotone increasing in m, bounded above by e^r_s - 1 = "
      f"{cont:.8f}.")
