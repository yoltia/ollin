"""
examples/lorenz.py
-------------------
Lorenz attractor: chaos and sensitive dependence on initial conditions.

Demonstrates:
- LorenzAttractor with classical parameters
- Sensitive dependence: two nearby trajectories diverge
- The same RK4 solver handling a 3D chaotic system
"""

import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ollin.core.solver import Solver
from ollin.core.integrators import RungeKutta4
from ollin.systems.nonlinear.lorenz import LorenzAttractor

lorenz = LorenzAttractor(sigma=10, rho=28, beta=8/3)
solver = Solver(RungeKutta4())

# ── Two nearby trajectories ────────────────────────────────────
eps = 1e-5
t, u1 = solver.solve(lorenz, u0=[1.0, 1.0, 1.0],          t0=0, tf=40, h=0.005)
t, u2 = solver.solve(lorenz, u0=[1.0+eps, 1.0, 1.0],      t0=0, tf=40, h=0.005)

separation = np.linalg.norm(u1 - u2, axis=1)
skip = 2000   # discard transient

# ── Plots ---─────────────
fig = plt.figure(figsize=(12, 5))

# Attractor
ax1 = fig.add_subplot(121, projection='3d')
ax1.plot(u1[skip:, 0], u1[skip:, 1], u1[skip:, 2],
         lw=0.4, color='steelblue', alpha=0.8)
ax1.set_title(r'Lorenz Attractor ($\sigma=10,\ \rho=28,\ \beta=8/3$)')
ax1.set_xlabel('x'); ax1.set_ylabel('y'); ax1.set_zlabel('z')

# Separation
ax2 = fig.add_subplot(122)
ax2.semilogy(t, separation)
ax2.set_title('Separation of nearby trajectories')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel(r'$|\delta \mathbf{u}(t)|$')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lorenz.png', dpi=150)
plt.show()
