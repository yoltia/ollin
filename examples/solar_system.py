"""
examples/solar_system.py
--------------------------
Planetary orbits: Kepler's third law verification.

Demonstrates:
- ThreeBodyProblem for Sun-Earth-Jupiter
- PlanetaryOrbit with kepler_third_law() method
- How the same solver handles 2-body and 3-body systems
"""

import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ollin.core.solver import Solver
from ollin.core.integrators import EulerCromer
from ollin.systems.gravity.orbits import PlanetaryOrbit, SOLAR_SYSTEM

solver = Solver(EulerCromer())

fig, ax = plt.subplots(figsize=(7, 7))
ax.plot(0, 0, 'o', color='gold', ms=14, label='Sun', zorder=5)

print("Kepler's Third Law: T²/a³ should be ≈ 1.0\n")

for name, data in list(SOLAR_SYSTEM.items())[:5]:
    r = data['radius']
    T = data['period']
    v = 2 * np.pi * r / T

    planet = PlanetaryOrbit(name=name)
    t, u   = solver.solve(planet, u0=[r, 0, 0, v],
                          t0=0, tf=T, h=0.001)

    ratio = planet.kepler_third_law(u, T)
    print(f"  {name:8s}  T²/a³ = {ratio}")

    ax.plot(u[:, 0], u[:, 1], label=name, lw=1.5)

ax.set_title("Planetary Orbits")
ax.set_xlabel("x (AU)")
ax.set_ylabel("y (AU)")
ax.set_aspect('equal')
ax.legend(frameon=False)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('solar_system.png', dpi=150)
plt.show()
