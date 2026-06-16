"""
ollin.systems.circuits
---------------------------
Electrical circuit systems: RC and RLC.

The mechanical-electrical analogy is explicit here:
    charge q       <-> position x
    current i=dq/dt <-> velocity v
    inductance L   <-> mass m
    1/C            <-> spring constant k
    resistance R   <-> damping b

This module illustrates that the Ollin correspondence
principle extends beyond mechanics: the same Solver that
integrates a pendulum integrates an electrical circuit.

Original implementation: Luis E. Sánchez González (2021)
Source repository: https://github.com/Luis2501/Fisica-Computacional-1
Migrated to Ollin v1.0.0: https://github.com/yoltia/ollin
Migrated to Ollin v1 architecture.
"""

import numpy as np
from ollin.core.system import ODESystem


class RCCircuit(ODESystem):
    """
    RC circuit with DC or AC voltage source.

    Equation of motion (charge on capacitor):
        dQ/dt = Vs(t)/R - Q/(R*C)

    State: u = [Q]   (charge on capacitor [C])

    Parameters
    ----------
    R : float
        Resistance [Ohm].
    C : float
        Capacitance [F].
    Vs : float or callable
        Voltage source. If float, treated as DC (constant).
        If callable, treated as AC: Vs(t) -> voltage [V].

    Examples
    --------
    >>> # DC source
    >>> circuit = RCCircuit(R=1e3, C=1e-6, Vs=5.0)
    >>> t, u = Solver(Euler()).solve(circuit, u0=[0.0], t0=0, tf=0.01, h=1e-6)

    >>> # AC source
    >>> import numpy as np
    >>> Vs = lambda t: np.cos(2*np.pi*100*t)   # 100 Hz
    >>> circuit = RCCircuit(R=1e3, C=1e-6, Vs=Vs)
    >>> t, u = Solver(Euler()).solve(circuit, u0=[1e-6], t0=0, tf=0.02, h=1e-6)
    >>> Q = u[:, 0]
    >>> Vc = Q / circuit.C   # voltage across capacitor
    """

    def __init__(self, R, C, Vs):
        self.R = R
        self.C = C

        if isinstance(Vs, (int, float)):
            self.Vs = lambda t: float(Vs)
        elif callable(Vs):
            self.Vs = Vs
        else:
            raise ValueError(
                "Vs must be a number (DC) or a callable (AC).")

    def __call__(self, u, t):
        Q = u[0]
        return [self.Vs(t) / self.R - Q / (self.R * self.C)]

    @property
    def time_constant(self):
        """RC time constant tau = R*C [s]."""
        return self.R * self.C

    def voltage_capacitor(self, Q):
        """Voltage across capacitor: Vc = Q/C [V]."""
        return Q / self.C

    def voltage_resistor(self, Q, t):
        """Voltage across resistor: Vr = Vs - Vc [V]."""
        return self.Vs(t) - self.voltage_capacitor(Q)


class RLCCircuit(ODESystem):
    """
    Series RLC circuit.

    Equation of motion:
        L * d²Q/dt² + R * dQ/dt + Q/C = 0

    Reduced to first-order system with state u = [Q, i]:
        dQ/dt = i
        di/dt = -(R/L)*i - Q/(L*C)

    Parameters
    ----------
    R : float
        Resistance [Ohm].
    L : float
        Inductance [H].
    C : float
        Capacitance [F].

    Examples
    --------
    >>> circuit = RLCCircuit(R=3e3, L=2e-3, C=1e-6)
    >>> t, u = Solver(Euler()).solve(circuit,
    ...                              u0=[1.4, 0.0],
    ...                              t0=0, tf=22e-3, h=1e-6)
    >>> Q = u[:, 0]   # charge [C]
    >>> i = u[:, 1]   # current [A]
    """

    def __init__(self, R, L, C):
        self.R = R
        self.L = L
        self.C = C

    def __call__(self, u, t):
        Q, i = u
        return [i,
                -(self.R / self.L) * i - Q / (self.L * self.C)]

    @property
    def natural_frequency(self):
        """Natural frequency omega_0 = 1/sqrt(L*C) [rad/s]."""
        return 1.0 / np.sqrt(self.L * self.C)

    @property
    def damping_ratio(self):
        """Damping ratio zeta = R/(2*sqrt(L/C))."""
        return self.R / (2.0 * np.sqrt(self.L / self.C))

    @property
    def regime(self):
        """Return 'underdamped', 'critically damped', or 'overdamped'."""
        z = self.damping_ratio
        if z < 1:
            return "underdamped"
        elif z == 1:
            return "critically damped"
        else:
            return "overdamped"
