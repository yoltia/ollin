"""
examples/pendulum.py
---------------------
Simple pendulum: comparing Euler, Euler-Cromer, and RK4.

Demonstrates:
- How to define a physical system (NonlinearPendulum)
- How to solve with different integrators (one line change)
- How to access raw array output for custom plotting
- Energy drift as a diagnostic of numerical quality
"""

import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ollin.core.solver import Solver
from ollin.core.integrators import Euler, EulerCromer, RungeKutta4
from ollin.systems.mechanics.pendulum import NonlinearPendulum

# ── System ---─────────────
pendulum = NonlinearPendulum(g=9.81, l=1.0, m=1.0)

# ── Initial conditions ---─
u0 = [np.pi / 3, 0.0]   # 60 degrees, at rest
t0, tf, h = 0.0, 15.0, 0.05

# ── Solve with three integrators ────────────────────────────────
t_eu, u_eu = Solver(Euler()).solve(pendulum, u0, t0, tf, h)
t_ec, u_ec = Solver(EulerCromer()).solve(pendulum, u0, t0, tf, h)
t_rk, u_rk = Solver(RungeKutta4()).solve(pendulum, u0, t0, tf, h)

# ── Energy ---─────────────
K_eu, U_eu, E_eu = pendulum.energy(u_eu)
K_ec, U_ec, E_ec = pendulum.energy(u_ec)
K_rk, U_rk, E_rk = pendulum.energy(u_rk)
E0 = E_rk[0]

# ── Plot ---───────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

ax1.plot(t_eu, u_eu[:, 0], label='Euler',        alpha=0.85)
ax1.plot(t_ec, u_ec[:, 0], label='Euler-Cromer', alpha=0.85)
ax1.plot(t_rk, u_rk[:, 0], label='RK4',         alpha=0.85, ls='--')
ax1.set_ylabel(r'$\theta$ (rad)')
ax1.set_title(r'Simple Pendulum — $\theta_0 = \pi/3$, $h = 0.05$ s')
ax1.legend(frameon=False); ax1.grid(alpha=0.3)

ax2.plot(t_eu, E_eu/E0, label='Euler',        alpha=0.85)
ax2.plot(t_ec, E_ec/E0, label='Euler-Cromer', alpha=0.85)
ax2.plot(t_rk, E_rk/E0, label='RK4',         alpha=0.85, ls='--')
ax2.axhline(1, color='black', lw=0.8, ls=':', alpha=0.5)
ax2.set_ylabel(r'$E(t)/E_0$')
ax2.set_xlabel('Time (s)')
ax2.legend(frameon=False); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('pendulum_comparison.png', dpi=150)
plt.show()
