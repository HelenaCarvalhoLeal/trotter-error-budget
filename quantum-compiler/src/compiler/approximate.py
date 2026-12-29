"""Approximate compilation by rounding rotation angles to a finite grid.

Every RX, RY and RZ angle is rounded to the nearest multiple of 2*pi / 2**bits, a model of finite-precision
rotation synthesis. A rotation R(theta) = exp(-i theta P / 2) moved by delta changes the unitary by

    || R(theta + delta) - R(theta) || = |exp(i delta / 2) - 1| <= |delta| / 2 <= pi / 2**(bits + 1),

and since unitaries preserve the operator norm, errors of single gates add:

    || W - V || <= G * pi / 2**(bits + 1),    G = number of rotation gates of V.

Unlike the numerical checks of the exact rewriting rules, this bound is analytic. All other gates are kept.
"""

import math

from qiskit import QuantumCircuit

ROTATIONS = ("rx", "ry", "rz")


def rotation_count(circuit: QuantumCircuit) -> int:
    return sum(1 for inst in circuit.data if inst.operation.name in ROTATIONS)


def rotation_error_bound(circuit: QuantumCircuit, bits: int) -> float:
    """Analytic bound on ||W - V|| for `quantize_rotations(circuit, bits)`."""
    _check_bits(bits)
    return rotation_count(circuit) * math.pi / 2 ** (bits + 1)


def quantize_rotations(circuit: QuantumCircuit, bits: int) -> QuantumCircuit:
    """Return a copy of `circuit` with every rotation angle rounded to a multiple of 2*pi / 2**bits."""
    _check_bits(bits)
    step = 2 * math.pi / 2**bits
    result = QuantumCircuit(*circuit.qregs, *circuit.cregs, global_phase=circuit.global_phase)
    for inst in circuit.data:
        op = inst.operation
        if op.name in ROTATIONS:
            op = op.copy()
            op.params = [round(float(op.params[0]) / step) * step]
        result.append(op, inst.qubits, inst.clbits)
    return result


def _check_bits(bits: int) -> None:
    if not isinstance(bits, int) or isinstance(bits, bool) or bits < 1:
        raise ValueError(f"bits must be a positive integer, got {bits!r}")
