"""Synthetic benchmark circuits with known optimization opportunities.

These circuits test the optimizer; they do not represent physical evolutions.
The expected optimal results are recorded in the tests.
"""

import math
from collections.abc import Callable

import numpy as np
from qiskit import QuantumCircuit


def self_inverse_pairs() -> QuantumCircuit:
    """Adjacent pairs of X, Y, Z, H and CX: everything cancels."""
    circuit = QuantumCircuit(2)
    circuit.x(0)
    circuit.x(0)
    circuit.h(1)
    circuit.h(1)
    circuit.y(0)
    circuit.y(0)
    circuit.z(1)
    circuit.z(1)
    circuit.cx(0, 1)
    circuit.cx(0, 1)
    return circuit


def rotation_fusion() -> QuantumCircuit:
    """Pairs of same-axis rotations: fuses into one RX, one RZ and one RY."""
    circuit = QuantumCircuit(2)
    circuit.rx(0.2, 0)
    circuit.rx(0.3, 0)
    circuit.rz(0.4, 1)
    circuit.rz(0.5, 1)
    circuit.ry(0.1, 0)
    circuit.ry(0.7, 0)
    return circuit


def inverse_rotations() -> QuantumCircuit:
    """Rotations that cancel, including RY(pi) RY(pi) = -I."""
    circuit = QuantumCircuit(2)
    circuit.rz(0.7, 0)
    circuit.rz(-0.7, 0)
    circuit.rx(1.1, 1)
    circuit.rx(-1.1, 1)
    circuit.ry(math.pi, 0)
    circuit.ry(math.pi, 0)
    return circuit


def null_gates() -> QuantumCircuit:
    """Identity gates and rotations by multiples of 2*pi around one H."""
    circuit = QuantumCircuit(2)
    circuit.rx(0.0, 0)
    circuit.id(1)
    circuit.rz(4 * math.pi, 1)
    circuit.ry(2 * math.pi, 0)
    circuit.h(0)
    return circuit


def commutation_through_cx() -> QuantumCircuit:
    """Non-adjacent pairs separated by gates that commute with them.

    RZ on the control and RX on the target commute with CX, so the RZ pair
    fuses across a CX and the CX pair cancels across RZ and RX.
    Optimal: RZ(0.7) on qubit 0 and RX(0.7) on qubit 1.
    """
    circuit = QuantumCircuit(2)
    circuit.rz(0.2, 0)
    circuit.cx(0, 1)
    circuit.rz(0.5, 0)
    circuit.rx(0.3, 1)
    circuit.cx(0, 1)
    circuit.rx(0.4, 1)
    return circuit


def blocked_by_noncommuting() -> QuantumCircuit:
    """Control case: every pair is separated by a gate that does not commute."""
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.rx(0.3, 0)
    circuit.cx(0, 1)
    circuit.rz(0.2, 1)
    circuit.h(1)
    circuit.rz(0.4, 1)
    return circuit


def random_circuit(num_qubits: int, num_gates: int, seed: int) -> QuantumCircuit:
    """Random circuit over {X, Y, Z, H, CX, RX, RY, RZ} with discrete angles.

    Angles are drawn from {+-pi/4, +-pi/2, pi}, so cancellations and fusions
    occur by chance. The result depends only on the arguments.
    """
    rng = np.random.default_rng(seed)
    names = ["x", "y", "z", "h", "cx", "rx", "ry", "rz"]
    angles = [math.pi / 4, -math.pi / 4, math.pi / 2, -math.pi / 2, math.pi]
    circuit = QuantumCircuit(num_qubits)
    for _ in range(num_gates):
        name = names[rng.integers(len(names))]
        if name == "cx":
            control, target = rng.choice(num_qubits, size=2, replace=False)
            circuit.cx(int(control), int(target))
        elif name.startswith("r"):
            angle = angles[rng.integers(len(angles))]
            getattr(circuit, name)(angle, int(rng.integers(num_qubits)))
        else:
            getattr(circuit, name)(int(rng.integers(num_qubits)))
    return circuit


SYNTHETIC_CIRCUITS: dict[str, Callable[[], QuantumCircuit]] = {
    "self_inverse_pairs": self_inverse_pairs,
    "rotation_fusion": rotation_fusion,
    "inverse_rotations": inverse_rotations,
    "null_gates": null_gates,
    "commutation_through_cx": commutation_through_cx,
    "blocked_by_noncommuting": blocked_by_noncommuting,
    "random_2q_seed7": lambda: random_circuit(2, 60, seed=7),
    "random_3q_seed11": lambda: random_circuit(3, 60, seed=11),
}
