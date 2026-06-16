"""
examples/quantum_oscillator.py
--------------------------------
Quantum harmonic oscillator: exact diagonalization.

Demonstrates:
- Quantum1D with harmonic and anharmonic potentials
- Comparison with analytical eigenvalues
- Wavefunction visualization
"""

import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ollin.systems.quantum.quantum1d import Quantum1D

# ── Harmonic oscillator ────────────────────────────────────────
system = Quantum1D(x_min=-8, x_max=8, N=1200)
system.harmonic_potential(omega=1.0)
evals, evecs = system.solve(n_states=8)
exact = system.harmonic_exact(n_states=8)

print("Quantum Harmonic Oscillator\n")
print(f"{'n':>3}  {'Numerical':>12}  {'Exact':>12}  {'Error':>10}")
print("-" * 42)
for n, (E, E_ex) in enumerate(zip(evals, exact)):
    print(f"{n:>3}  {E:>12.6f}  {E_ex:>12.6f}  {abs(E-E_ex):>10.2e}")

# ── Plot wavefunctions ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax = axes[0]
ax.plot(system.x, system.V, 'k-', lw=2, label='V(x)')
for n in range(6):
    psi = evecs[:, n]
    E   = evals[n]
    ax.plot(system.x, 0.5*psi + E, label=rf'$\psi_{n}$')
    ax.axhline(E, color='gray', ls='--', alpha=0.4, lw=0.8)
ax.set_xlim(-6, 6); ax.set_ylim(-0.5, 7)
ax.set_xlabel('x'); ax.set_ylabel('Energy')
ax.set_title('Harmonic Oscillator — Wavefunctions')
ax.legend(ncol=2, fontsize=8, frameon=False)
ax.grid(alpha=0.3)

# ── Anharmonic ---───────
system2 = Quantum1D(x_min=-8, x_max=8, N=1200)
system2.quartic_potential(omega=1.0, lam=0.5)
evals2, evecs2 = system2.solve(n_states=8)

ax2 = axes[1]
ax2.plot(system2.x, system2.V, 'k-', lw=2, label='V(x)')
for n in range(6):
    psi = evecs2[:, n]
    E   = evals2[n]
    ax2.plot(system2.x, 0.4*psi + E, label=rf'$\psi_{n}$')
    ax2.axhline(E, color='gray', ls='--', alpha=0.4, lw=0.8)
ax2.set_xlim(-6, 6); ax2.set_ylim(-0.5, 10)
ax2.set_xlabel('x')
ax2.set_title(r'Anharmonic Oscillator — $\lambda=0.5$')
ax2.legend(ncol=2, fontsize=8, frameon=False)
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('quantum_oscillator.png', dpi=150)
plt.show()
