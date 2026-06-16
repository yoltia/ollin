"""
examples/tight_binding.py
---------------------------
Tight-binding models: from simple chain to graphene.

Demonstrates:
- 1D tight-binding band structure vs exact diagonalization
- SSH model: trivial vs topological phase, edge states
- Graphene Dirac cone

This is an advanced example showing that Ollin's correspondence
principle extends naturally to condensed matter:
    - Crystal = PhysicalSystem
    - Lattice parameters (t, N) = attributes
    - Hamiltonian, band structure = methods
"""

import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ollin.systems.condensed.tight_binding import TightBinding1D, SSH, Graphene

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 11,
    'axes.labelsize': 12, 'axes.titlesize': 11,
    'legend.fontsize': 9, 'xtick.labelsize': 9,
    'ytick.labelsize': 9,
})
BLUE = '#2C5F8A'; RED = '#C0392B'; GREEN = '#1E7A4A'; GRAY = '#555555'

fig = plt.figure(figsize=(13, 9))
gs  = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.38)

# ── Panel (a): 1D chain — numerical vs analytical ─────────────────
ax1 = fig.add_subplot(gs[0, 0])
chain = TightBinding1D(N=50, t=1.0)
E_num, _ = chain.solve()
k_an, E_an = chain.band_structure()

ax1.plot(k_an, E_an, color=BLUE, lw=2, label='Analytical E(k)')
k_num = np.arccos(-E_num/(2*chain.t_hop))  # inverse of E(k) = -2t cos(ka)
ax1.scatter(k_num, E_num, color=RED, s=15, zorder=5,
            label='Numerical eigenvalues', alpha=0.7)
ax1.set_xlabel('k (1/a)'); ax1.set_ylabel('E / t')
ax1.set_title('1D Tight-Binding Chain')
ax1.legend(frameon=False); ax1.grid(True, alpha=0.2)
ax1.text(-0.15, 1.05, '(a)', transform=ax1.transAxes,
         fontsize=12, fontweight='bold')
for sp in ['top','right']: ax1.spines[sp].set_visible(False)

# ── Panel (b): SSH trivial phase ──────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ssh_trivial = SSH(N=20, t1=1.0, t2=0.3)  # t1 > t2: trivial
E_t, psi_t = ssh_trivial.solve()
colors_t = [RED if abs(e) < 0.1 else BLUE for e in E_t]
ax2.bar(range(len(E_t)), E_t, color=colors_t, width=0.6, alpha=0.85)
ax2.axhline(0, color=GRAY, lw=0.8, ls='--', alpha=0.5)
ax2.set_xlabel('State index'); ax2.set_ylabel('E / t')
ax2.set_title(f'SSH Trivial (t₁={ssh_trivial.t1}, t₂={ssh_trivial.t2})\nW = {ssh_trivial.winding_number}')
ax2.text(-0.15, 1.05, '(b)', transform=ax2.transAxes,
         fontsize=12, fontweight='bold')
for sp in ['top','right']: ax2.spines[sp].set_visible(False)

# ── Panel (c): SSH topological phase — edge states ─────────────────
ax3 = fig.add_subplot(gs[0, 2])
ssh_topo = SSH(N=20, t1=0.3, t2=1.0)   # t1 < t2: topological
E_tp, psi_tp = ssh_topo.solve()
colors_tp = [RED if abs(e) < 0.05 else BLUE for e in E_tp]
ax3.bar(range(len(E_tp)), E_tp, color=colors_tp, width=0.6, alpha=0.85)
ax3.axhline(0, color=GRAY, lw=0.8, ls='--', alpha=0.5)
# Highlight zero modes
zero_idx = np.argsort(np.abs(E_tp))[:2]
ax3.bar(zero_idx, E_tp[zero_idx], color=RED, width=0.6,
        label='Edge states (E≈0)', alpha=1.0)
ax3.set_xlabel('State index'); ax3.set_ylabel('E / t')
ax3.set_title(f'SSH Topological (t₁={ssh_topo.t1}, t₂={ssh_topo.t2})\nW = {ssh_topo.winding_number}')
ax3.legend(frameon=False, fontsize=8)
ax3.text(-0.15, 1.05, '(c)', transform=ax3.transAxes,
         fontsize=12, fontweight='bold')
for sp in ['top','right']: ax3.spines[sp].set_visible(False)

# ── Panel (d): SSH edge state wavefunctions ───────────────────────
ax4 = fig.add_subplot(gs[1, 0])
for i, idx in enumerate(zero_idx):
    label = f'Edge state {i+1} (E={E_tp[idx]:.3f})'
    ax4.plot(np.abs(psi_tp[:, idx])**2, lw=1.8,
             color=[RED, GREEN][i], label=label, alpha=0.9)
ax4.set_xlabel('Site index'); ax4.set_ylabel(r'$|\psi|^2$')
ax4.set_title('SSH Edge State Wavefunctions')
ax4.legend(frameon=False); ax4.grid(True, alpha=0.2)
ax4.text(-0.15, 1.05, '(d)', transform=ax4.transAxes,
         fontsize=12, fontweight='bold')
for sp in ['top','right']: ax4.spines[sp].set_visible(False)

# ── Panel (e): SSH phase diagram ──────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
t2_vals = np.linspace(0.1, 2.0, 100)
gaps = [SSH(N=20, t1=1.0, t2=t2).gap for t2 in t2_vals]
ax5.plot(t2_vals, gaps, color=BLUE, lw=2)
ax5.axvline(1.0, color=RED, lw=1.5, ls='--', label='Critical point (t₂=t₁)')
ax5.fill_between(t2_vals, gaps, where=[t2 < 1.0 for t2 in t2_vals],
                 alpha=0.15, color=GRAY, label='Trivial (W=0)')
ax5.fill_between(t2_vals, gaps, where=[t2 > 1.0 for t2 in t2_vals],
                 alpha=0.15, color=BLUE, label='Topological (W=1)')
ax5.set_xlabel('t₂ / t'); ax5.set_ylabel('Gap = 2|t₁ - t₂|')
ax5.set_title('SSH Phase Diagram (t₁=1)')
ax5.legend(frameon=False, fontsize=8); ax5.grid(True, alpha=0.2)
ax5.text(-0.15, 1.05, '(e)', transform=ax5.transAxes,
         fontsize=12, fontweight='bold')
for sp in ['top','right']: ax5.spines[sp].set_visible(False)

# ── Panel (f): Graphene Dirac cone ───────────────────────────────
ax6 = fig.add_subplot(gs[1, 2], projection='3d')
graphene = Graphene(t=2.7, a=2.46)
dkx, dky, Ep, Em = graphene.dirac_cone(nk=40, radius=0.8)
ax6.plot_surface(dkx, dky, Ep, cmap='Blues', alpha=0.75, linewidth=0)
ax6.plot_surface(dkx, dky, Em, cmap='Reds',  alpha=0.75, linewidth=0)
ax6.set_xlabel('δkx'); ax6.set_ylabel('δky'); ax6.set_zlabel('E (eV)')
ax6.set_title('Graphene Dirac Cone\n(near K point)')
ax6.text2D(-0.08, 1.02, '(f)', transform=ax6.transAxes,
           fontsize=12, fontweight='bold')

fig.suptitle('Tight-Binding Models — Ollin Condensed Matter Module',
             fontsize=13, y=1.01)
plt.savefig('tight_binding.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nSummary:")
print(f"1D chain bandwidth:       W = {chain.bandwidth:.2f} t")
print(f"SSH trivial  — winding:   W = {ssh_trivial.winding_number}")
print(f"SSH topolog. — winding:   W = {ssh_topo.winding_number}")
print(f"SSH topolog. — gap:       {ssh_topo.gap:.2f} t")
print(f"Graphene — Fermi velocity: {graphene.fermi_velocity:.2e} m/s")
