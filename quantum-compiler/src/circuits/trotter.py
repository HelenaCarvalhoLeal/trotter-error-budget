"""First- and second-order Trotter circuits for the two-spin transverse-field Ising model."""

import math
from numbers import Integral, Real

from qiskit import QuantumCircuit


def trotter_circuit(J: float, h: float, t: float, steps: int) -> QuantumCircuit:
    """Build the first-order Trotter approximation of exp(-i H t).

    Each step applies the interaction term first and the field term second, so
    as an operator (rightmost acts first) one step is

        exp(+i h dt (X0 + X1)) exp(+i J dt Z0 Z1),    dt = t / steps.

    With Qiskit's definitions RZ(a) = exp(-i a Z / 2) and
    RX(a) = exp(-i a X / 2), this requires the angles -2 J dt and -2 h dt.

    The circuit is deliberately left unoptimized (zero-angle rotations are kept
    and no transpiler pass is run): it is the baseline for the future compiler.

    Args:
        J: Spin-spin coupling strength.
        h: Transverse field strength.
        t: Total evolution time (may be zero or negative).
        steps: Number of Trotter steps, a positive integer.

    Raises:
        TypeError: If `steps` is not an integer or J, h, t are not real numbers.
        ValueError: If `steps` is not positive or J, h, t are not finite.
    """
    _validate_parameters(J, h, t, steps)
    dt = t / steps
    circuit = QuantumCircuit(2)
    for _ in range(steps):
        _append_interaction(circuit, J, dt)
        _append_transverse_field(circuit, h, dt)
    return circuit


def second_order_trotter_circuit(
    J: float, h: float, t: float, steps: int
) -> QuantumCircuit:
    """Build the second-order (Strang) approximation of exp(-i H t).

    With A the field term and B the interaction term, each step is the
    symmetric product

        exp(-i A dt/2) exp(-i B dt) exp(-i A dt/2),    dt = t / steps,

    whose error is O(t^3 / steps^2). Each half step is one RX(-h dt) per qubit.

    The half steps at the boundary between consecutive steps are emitted as
    separate gates (two RX in a row on each qubit), not merged: merging them is
    left to the optimizer, so the circuit remains an honest baseline.

    Args and exceptions are as in `trotter_circuit`.
    """
    _validate_parameters(J, h, t, steps)
    dt = t / steps
    circuit = QuantumCircuit(2)
    for _ in range(steps):
        _append_transverse_field(circuit, h, dt / 2)
        _append_interaction(circuit, J, dt)
        _append_transverse_field(circuit, h, dt / 2)
    return circuit


def _validate_parameters(J: float, h: float, t: float, steps: int) -> None:
    if isinstance(steps, bool) or not isinstance(steps, Integral):
        raise TypeError(f"steps must be an integer, got {type(steps).__name__}")
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    for name, value in (("J", J), ("h", h), ("t", t)):
        if not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value}")


def _append_interaction(circuit: QuantumCircuit, J: float, dt: float) -> None:
    """Append exp(+i J dt Z0 Z1) as CX - RZ - CX."""
    circuit.cx(0, 1)
    circuit.rz(-2 * J * dt, 1)
    circuit.cx(0, 1)


def _append_transverse_field(circuit: QuantumCircuit, h: float, dt: float) -> None:
    """Append exp(+i h dt (X0 + X1)) as one RX on each qubit."""
    circuit.rx(-2 * h * dt, 0)
    circuit.rx(-2 * h * dt, 1)
