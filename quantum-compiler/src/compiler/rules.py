"""Local rewrite rules.

A rule looks at the gate at a given index and either returns an exactly
equivalent circuit (global phase included, tracked in `GateSequence`) or None.
Pairs of gates need not be adjacent: a partner further along is accepted when
every gate in between that shares a qubit commutes with it (see
`commutation.commute`). The partner always has the same name and qubits as the
first gate, so it commutes with those gates too and can be moved next to it.

To add a rule, subclass `RewriteRule` and pass it to `engine.optimize`.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

from src.compiler.commutation import commute
from src.compiler.ir import (
    IDENTITY_GATES,
    ROTATION_GATES,
    SELF_INVERSE_GATES,
    Gate,
    GateSequence,
)

ANGLE_ATOL = 1e-12
_TWO_PI = 2 * math.pi
_FOUR_PI = 4 * math.pi


class RewriteRule(ABC):
    """A local rewrite that preserves the circuit's unitary exactly."""

    name: ClassVar[str]

    @abstractmethod
    def rewrite(self, circuit: GateSequence, index: int) -> GateSequence | None:
        """Return the circuit rewritten at `index`, or None if not applicable."""


def wrap_angle(angle: float) -> float:
    """Reduce a rotation angle to [-2*pi, 2*pi]; rotations are 4*pi periodic."""
    return math.remainder(angle, _FOUR_PI)


def identity_phase(angle: float, atol: float = ANGLE_ATOL) -> float | None:
    """Return phi with R(angle) = e^{i phi} I for a Pauli rotation, else None.

    R(0) = I and R(+-2*pi) = -I.
    """
    wrapped = wrap_angle(angle)
    if abs(wrapped) <= atol:
        return 0.0
    if abs(abs(wrapped) - _TWO_PI) <= atol:
        return math.pi
    return None


def find_partner(
    gates: tuple[Gate, ...], index: int, is_partner: Callable[[Gate], bool]
) -> int | None:
    """Return the index of the next partner of gates[index], if reachable.

    Scans forward, skipping gates on other qubits and gates that commute with
    gates[index]; stops at the first gate that blocks. A candidate partner must
    have the same name and qubits as gates[index].
    """
    gate = gates[index]
    for position in range(index + 1, len(gates)):
        other = gates[position]
        if not set(other.qubits) & set(gate.qubits):
            continue
        if other.name == gate.name and other.qubits == gate.qubits and is_partner(other):
            return position
        if not commute(gate, other):
            return None
    return None


def _edit(
    circuit: GateSequence,
    remove: tuple[int, ...],
    replace: dict[int, Gate] | None = None,
    phase_shift: float = 0.0,
) -> GateSequence:
    replace = replace or {}
    gates = [
        replace.get(i, gate) for i, gate in enumerate(circuit.gates) if i not in remove
    ]
    return circuit.with_gates(gates, phase_shift)


@dataclass(frozen=True)
class NullGateRemoval(RewriteRule):
    """Remove identity gates and rotations by a multiple of 2*pi."""

    name: ClassVar[str] = "null_gate_removal"
    atol: float = ANGLE_ATOL

    def rewrite(self, circuit: GateSequence, index: int) -> GateSequence | None:
        gate = circuit.gates[index]
        if gate.name in IDENTITY_GATES:
            return _edit(circuit, (index,))
        if gate.name in ROTATION_GATES:
            phase = identity_phase(gate.angle, self.atol)
            if phase is not None:
                return _edit(circuit, (index,), phase_shift=phase)
        return None


@dataclass(frozen=True)
class SelfInverseCancellation(RewriteRule):
    """Cancel G ... G for self-inverse G in {X, Y, Z, H, CX}."""

    name: ClassVar[str] = "self_inverse_cancellation"

    def rewrite(self, circuit: GateSequence, index: int) -> GateSequence | None:
        if circuit.gates[index].name not in SELF_INVERSE_GATES:
            return None
        partner = find_partner(circuit.gates, index, lambda _: True)
        if partner is None:
            return None
        return _edit(circuit, (index, partner))


@dataclass(frozen=True)
class InverseRotationCancellation(RewriteRule):
    """Cancel R(a) ... R(b) about the same axis when a + b is a multiple of 2*pi."""

    name: ClassVar[str] = "inverse_rotation_cancellation"
    atol: float = ANGLE_ATOL

    def rewrite(self, circuit: GateSequence, index: int) -> GateSequence | None:
        gate = circuit.gates[index]
        if gate.name not in ROTATION_GATES:
            return None
        partner = find_partner(circuit.gates, index, lambda _: True)
        if partner is None:
            return None
        phase = identity_phase(gate.angle + circuit.gates[partner].angle, self.atol)
        if phase is None:
            return None
        return _edit(circuit, (index, partner), phase_shift=phase)


@dataclass(frozen=True)
class RotationFusion(RewriteRule):
    """Fuse R(a) ... R(b) about the same axis on the same qubit into R(a + b)."""

    name: ClassVar[str] = "rotation_fusion"

    def rewrite(self, circuit: GateSequence, index: int) -> GateSequence | None:
        gate = circuit.gates[index]
        if gate.name not in ROTATION_GATES:
            return None
        partner = find_partner(circuit.gates, index, lambda _: True)
        if partner is None:
            return None
        angle = wrap_angle(gate.angle + circuit.gates[partner].angle)
        fused = Gate(gate.name, gate.qubits, (angle,))
        return _edit(circuit, (partner,), replace={index: fused})


DEFAULT_RULES: tuple[RewriteRule, ...] = (
    NullGateRemoval(),
    SelfInverseCancellation(),
    InverseRotationCancellation(),
    RotationFusion(),
)
