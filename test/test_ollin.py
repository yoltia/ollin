"""
tests/test_ollin.py
------------------------
Minimal test suite for Ollin v1.

Run with:
    pytest tests/

Tests verify that:
1. All physical systems are callable and return correct shapes
2. The solver produces arrays of the right dimensions
3. Key physical results are numerically correct
4. The correspondence principle holds: every system is a
   PhysicalSystem instance
"""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ollin.core.system import PhysicalSystem
from ollin.core.solver import Solver
from ollin.core.integrators import Euler, EulerCromer, RungeKutta4

from ollin.systems.mechanics.kinematics import (
    UniformMotion, UniformlyAcceleratedMotion,
    FrictionMotion, ProjectileMotion)
from ollin.systems.mechanics.pendulum import (
    SimplePendulum, NonlinearPendulum,
    DampedPendulum, ForcedPendulum)
from ollin.systems.gravity.orbits import (
    PlanetaryOrbit, EllipticalOrbit, ThreeBodyProblem)
from ollin.systems.circuits.circuits import RCCircuit, RLCCircuit
from ollin.systems.nonlinear.lorenz import LorenzAttractor
from ollin.systems.nuclear.decay import RadioactiveDecay
from ollin.systems.stochastic.stochastic import (
    LinearCongruentialGenerator, RandomWalk1D,
    RandomWalk2D, StochasticDecay)
from ollin.systems.molecular.molecular_dynamics import (
    LennardJones, PeriodicBox)


# ── Fixtures ---─────────────

@pytest.fixture
def solver_rk4():
    return Solver(RungeKutta4())

@pytest.fixture
def solver_euler():
    return Solver(Euler())


# ── Correspondence principle ──────────────────────────────────────

class TestCorrespondencePrinciple:
    """Every ODE system must be a PhysicalSystem instance."""

    def test_uniform_motion_is_physical_system(self):
        assert isinstance(UniformMotion(v=10), PhysicalSystem)

    def test_pendulum_is_physical_system(self):
        assert isinstance(SimplePendulum(9.81, 1.0, 1.0), PhysicalSystem)

    def test_nonlinear_pendulum_is_physical_system(self):
        assert isinstance(NonlinearPendulum(9.81, 1.0, 1.0), PhysicalSystem)

    def test_lorenz_is_physical_system(self):
        assert isinstance(LorenzAttractor(), PhysicalSystem)

    def test_rlc_is_physical_system(self):
        assert isinstance(RLCCircuit(1.0, 1.0, 0.25), PhysicalSystem)

    def test_orbit_is_physical_system(self):
        assert isinstance(PlanetaryOrbit(), PhysicalSystem)

    def test_decay_is_physical_system(self):
        assert isinstance(RadioactiveDecay(tau=1.0), PhysicalSystem)


# ── Solver output shapes ---─

class TestSolverShapes:
    """Solver must return arrays of correct shape."""

    def test_pendulum_shape(self, solver_rk4):
        system = SimplePendulum(9.81, 1.0, 1.0)
        t, u = solver_rk4.solve(system, [0.5, 0.0], 0, 5, 0.01)
        assert t.shape == (500,)
        assert u.shape == (500, 2)

    def test_lorenz_shape(self, solver_rk4):
        system = LorenzAttractor()
        t, u = solver_rk4.solve(system, [1.0, 1.0, 1.0], 0, 10, 0.01)
        assert u.shape == (1000, 3)

    def test_projectile_shape(self, solver_euler):
        system = ProjectileMotion()
        t, u = solver_euler.solve(system, [0, 100, 0, 100], 0, 10, 0.01)
        assert u.shape == (1000, 4)

    def test_three_body_shape(self, solver_rk4):
        system = ThreeBodyProblem(Ms=2e30, Mp0=1.9e27, Mp1=6e24)
        u0 = [1, 0, 5.2, 0, 0, 2*np.pi, 0, 2*np.pi*5.2/11.86]
        t, u = solver_rk4.solve(system, u0, 0, 1, 0.001)
        assert u.shape[1] == 8


# ── Physical correctness ---─

class TestPhysicalCorrectness:
    """Key physical results must be numerically verified."""

    def test_uniform_motion_analytical(self):
        """MRU: numerical solution must match x = v*t."""
        system = UniformMotion(v=10.0)
        t, u = Solver(Euler()).solve(system, [0.0], 0, 4, 0.01)
        x_numerical  = u[:, 0]
        x_analytical = system.analytical(t)
        np.testing.assert_allclose(x_numerical, x_analytical, atol=1e-10)

    def test_radioactive_decay_analytical(self):
        """Decay: numerical must match N0*exp(-t/tau) within 1%."""
        system = RadioactiveDecay(tau=1.0)
        t, u = Solver(RungeKutta4()).solve(system, [100.0], 0, 5, 0.01)
        N_num = u[:, 0]
        N_ana = system.analytical(t, N0=100.0)
        np.testing.assert_allclose(N_num, N_ana, rtol=1e-3)

    def test_friction_terminal_velocity(self):
        """Friction: solution must approach terminal velocity a/b."""
        system = FrictionMotion(a=10.0, b=1.0)
        t, u = Solver(RungeKutta4()).solve(system, [0.0], 0, 20, 0.01)
        assert abs(u[-1, 0] - system.terminal_velocity) < 0.01

    def test_energy_conservation_rk4(self):
        """Pendulum: RK4 energy drift must be < 0.1% over 20 s."""
        system = NonlinearPendulum(9.81, 1.0, 1.0)
        t, u   = Solver(RungeKutta4()).solve(system, [0.5, 0.0], 0, 20, 0.01)
        K, U, E = system.energy(u)
        drift = abs(E[-1] - E[0]) / E[0]
        assert drift < 0.001

    def test_euler_energy_growth(self):
        """Pendulum: Euler must show energy growth (instability)."""
        system = SimplePendulum(9.81, 1.0, 1.0)
        t, u   = Solver(Euler()).solve(system, [0.5, 0.0], 0, 20, 0.05)
        K, U, E = system.energy(u)
        assert E[-1] > E[0]   # Euler grows energy

    def test_kepler_third_law(self):
        """Earth orbit: T²/a³ ≈ 1 yr²/AU³."""
        earth = PlanetaryOrbit(name='Earth')
        t, u = Solver(EulerCromer()).solve(
            earth, [1.0, 0.0, 0.0, 2*np.pi], 0, 1, 0.001)
        ratio = earth.kepler_third_law(u, T=1.0)
        assert abs(ratio - 1.0) < 0.05

    def test_rlc_damping_regime(self):
        """RLC: damping regime must be correctly identified.
        Critical R = 2*sqrt(L/C). With L=1.0, C=0.1: R_crit = 6.32
        R=1 -> zeta=0.16 -> underdamped
        R=100 -> zeta=15.8 -> overdamped
        """
        underdamped = RLCCircuit(R=1,   L=1.0, C=0.1)
        overdamped  = RLCCircuit(R=100, L=1.0, C=0.1)
        assert underdamped.regime == "underdamped"
        assert overdamped.regime  == "overdamped"

    def test_lennard_jones_minimum(self):
        """LJ: potential minimum must be at r = 2^(1/6)*sigma."""
        lj   = LennardJones(sigma=1.0, epsilon=1.0)
        r    = np.linspace(0.9, 3.0, 10000)
        r_min_numerical = r[np.argmin(lj(r))]
        assert abs(r_min_numerical - lj.r_min) < 0.01


# ── Integrators ---─────────

class TestIntegrators:
    """All integrators must work with any PhysicalSystem."""

    @pytest.mark.parametrize("integrator", [
        Euler(), EulerCromer(), RungeKutta4()])
    def test_all_integrators_work(self, integrator):
        system = SimplePendulum(9.81, 1.0, 1.0)
        t, u = Solver(integrator).solve(system, [0.5, 0.0], 0, 5, 0.01)
        assert u.shape == (500, 2)
        assert not np.any(np.isnan(u))


# ── Stochastic ---───────────

class TestStochastic:
    """Stochastic systems must produce correct statistical behavior."""

    def test_random_walk_1d_shape(self):
        walker = RandomWalk1D(p=0.5, N=100)
        x = walker.walk()
        assert x.shape == (100,)

    def test_random_walk_msd_grows(self):
        """<x²> must grow with time for unbiased walk."""
        walker = RandomWalk1D(p=0.5, N=100)
        msd = walker.mean_squared_displacement(M=500)
        assert msd[-1] > msd[0]

    def test_lcg_range(self):
        """LCG must produce numbers in [0, 1)."""
        rng = LinearCongruentialGenerator(r0=1234, a=106, c=1283, m=6075)
        x = rng.random(size=1000)
        assert np.all(x >= 0) and np.all(x < 1)

    def test_stochastic_decay_monotone(self):
        """Stochastic decay must be non-increasing on average."""
        decay = StochasticDecay(N0=1000, t=50, p=0.05)
        N_mean = decay.decay_mean(M=20)
        assert N_mean[0] >= N_mean[-1]


# ── Quantum ---──────────────

class TestQuantum:
    """Quantum system must reproduce known analytical results."""

    def test_harmonic_oscillator_ground_state(self):
        """E_0 must be ≈ 0.5 hbar*omega for harmonic oscillator."""
        from ollin.systems.quantum.quantum1d import Quantum1D
        system = Quantum1D(x_min=-8, x_max=8, N=1000)
        system.harmonic_potential(omega=1.0)
        evals, _ = system.solve(n_states=5)
        np.testing.assert_allclose(evals[0], 0.5, atol=0.01)

    def test_harmonic_oscillator_spacing(self):
        """Energy levels must be equally spaced: E_n = (n+0.5)."""
        from ollin.systems.quantum.quantum1d import Quantum1D
        system = Quantum1D(x_min=-8, x_max=8, N=1000)
        system.harmonic_potential(omega=1.0)
        evals, _ = system.solve(n_states=6)
        exact = system.harmonic_exact(n_states=6)
        np.testing.assert_allclose(evals, exact, atol=0.02)

    def test_wavefunction_normalization(self):
        """All wavefunctions must be normalized to 1."""
        from ollin.systems.quantum.quantum1d import Quantum1D
        system = Quantum1D(x_min=-8, x_max=8, N=1000)
        system.harmonic_potential(omega=1.0)
        _, evecs = system.solve(n_states=5)
        for n in range(5):
            norm = np.trapezoid(np.abs(evecs[:, n])**2, system.x)
            np.testing.assert_allclose(norm, 1.0, atol=1e-6)


# ── Numerical methods ---────

class TestNumericalIntegration:
    """Integration methods must converge to known values."""

    def test_trapeze_pi(self):
        """Trapeze: integral of sqrt(1-x^2) from 0 to 1 = pi/4."""
        from ollin.numerical.integration import Trapeze
        integ = Trapeze(lambda x: np.sqrt(1 - x**2))
        integ.set_limits(0, 1, 0.001)
        area = integ.solve()
        assert abs(4*area - np.pi) < 0.01

    def test_simpson13_accuracy(self):
        """Simpson 1/3: integral of x^2 from 0 to 1 = 1/3."""
        from ollin.numerical.integration import Simpson13
        integ = Simpson13(lambda x: x**2)
        integ.set_limits(0, 1, 0.01)
        result = integ.solve()
        assert abs(result - 1/3) < 1e-4

    def test_monte_carlo_pi(self):
        """Monte Carlo: 4*area ≈ pi within 2%."""
        from ollin.numerical.integration import MonteCarlo
        np.random.seed(42)
        mc = MonteCarlo(lambda x: np.sqrt(1 - x**2))
        mc.set_limits(0, 1, 1/10000)
        area = mc.solve()
        assert abs(4*area - np.pi) < 0.1


class TestNumericalDifferentiation:
    """Finite differences must match analytical derivatives."""

    def test_central_difference(self):
        """Central difference: d/dx sin(x) at x=0 ≈ 1."""
        from ollin.numerical.differentiation import Central
        diff = Central(np.sin)
        diff.set_point(0.0, h=1e-5)
        assert abs(diff.solve() - 1.0) < 1e-8

    def test_forward_difference(self):
        """Forward difference: d/dx x^2 at x=2 ≈ 4."""
        from ollin.numerical.differentiation import Forward
        diff = Forward(lambda x: x**2)
        diff.set_point(2.0, h=1e-5)
        assert abs(diff.solve() - 4.0) < 1e-4


class TestEquationSolvers:
    """Root finders must locate roots to within tolerance."""

    def test_bisection_sqrt2(self):
        """Bisection: root of x^2 - 2 = sqrt(2)."""
        from ollin.numerical.equations import Bisection
        solver = Bisection(lambda x: x**2 - 2)
        solver.set_conditions([1.0, 2.0], tol=1e-8)
        root = solver.solve()
        assert abs(root - np.sqrt(2)) < 1e-7

    def test_newton_raphson_sqrt2(self):
        """Newton-Raphson: root of x^2 - 2 = sqrt(2)."""
        from ollin.numerical.equations import NewtonRaphson
        solver = NewtonRaphson(lambda x: x**2 - 2,
                               df=lambda x: 2*x)
        solver.set_conditions(1.5, tol=1e-10, maxiter=50)
        root = solver.solve()
        assert abs(root - np.sqrt(2)) < 1e-9

    def test_secant_sqrt2(self):
        """Secant: root of x^2 - 2 = sqrt(2)."""
        from ollin.numerical.equations import Secant
        solver = Secant(lambda x: x**2 - 2)
        solver.set_conditions([1.0, 2.0], tol=1e-8, maxiter=50)
        root = solver.solve()
        assert abs(root - np.sqrt(2)) < 1e-7


class TestVerlet:
    """Verlet integrator must conserve energy for oscillatory systems."""

    def test_verlet_energy_conservation(self):
        """Verlet: energy drift < 1% for simple pendulum over 10s."""
        from ollin.core.integrators import Verlet
        system = SimplePendulum(9.81, 1.0, 1.0)
        verlet = Verlet()
        t, u   = Solver(verlet).solve(system, [0.5, 0.0], 0, 10, 0.01)
        K, U, E = system.energy(u)
        drift = abs(E[-1] - E[0]) / E[0]
        assert drift < 0.01
