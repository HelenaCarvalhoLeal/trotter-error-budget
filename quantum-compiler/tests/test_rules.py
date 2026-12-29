import math

import numpy as np
import pytest

from src.compiler.ir import Gate, GateSequence, to_qiskit
from src.compiler.rules import (
    InverseRotationCancellation,
    NullGateRemoval,
    RotationFusion,
    SelfInverseCancellation,
    identity_phase,
    wrap_angle,
)
from src.verification.equivalence import circuit_to_unitary


def seq(*gates: Gate, num_qubits: int = 2) -> GateSequence:
    return GateSequence(num_qubits, gates)


def unitary(sequence: GateSequence) -> np.ndarray:
    return circuit_to_unitary(to_qiskit(sequence))


def assert_exactly_equal(before: GateSequence, after: GateSequence) -> None:
    """Equal including global phase: rules must track the phase they change."""
    np.testing.assert_allclose(unitary(after), unitary(before), atol=1e-12)


@pytest.mark.parametrize(
    "angle,expected",
    [(0.0, 0.0), (4 * math.pi, 0.0), (2 * math.pi, math.pi), (-2 * math.pi, math.pi),
     (0.3, None), (math.pi, None)],
)
def test_identity_phase(angle: float, expected: float | None) -> None:
    assert identity_phase(angle) == expected


def test_wrap_angle_preserves_rotation() -> None:
    for angle in (5.0, -9.0, 13.3):
        wrapped = wrap_angle(angle)
        assert -2 * math.pi <= wrapped <= 2 * math.pi
        assert_exactly_equal(seq(Gate("rx", (0,), (angle,))), seq(Gate("rx", (0,), (wrapped,))))


@pytest.mark.parametrize(
    "gate",
    [Gate("id", (0,)), Gate("rz", (0,), (0.0,)), Gate("rx", (1,), (2 * math.pi,)),
     Gate("ry", (0,), (-4 * math.pi,))],
)
def test_null_gate_removal(gate: Gate) -> None:
    before = seq(Gate("h", (1,)), gate)
    after = NullGateRemoval().rewrite(before, 1)
    assert after is not None and after.gates == (Gate("h", (1,)),)
    assert_exactly_equal(before, after)


def test_null_gate_removal_ignores_real_rotations() -> None:
    assert NullGateRemoval().rewrite(seq(Gate("rx", (0,), (0.1,))), 0) is None


@pytest.mark.parametrize("name", ["x", "y", "z", "h"])
def test_self_inverse_single_qubit(name: str) -> None:
    before = seq(Gate(name, (0,)), Gate(name, (0,)))
    after = SelfInverseCancellation().rewrite(before, 0)
    assert after is not None and after.gates == ()
    assert_exactly_equal(before, after)


def test_cx_cancels_across_commuting_gates() -> None:
    before = seq(Gate("cx", (0, 1)), Gate("rz", (0,), (0.3,)), Gate("x", (1,)),
                 Gate("h", (2,)), Gate("cx", (0, 1)), num_qubits=3)
    after = SelfInverseCancellation().rewrite(before, 0)
    assert after is not None and len(after.gates) == 3
    assert_exactly_equal(before, after)


@pytest.mark.parametrize(
    "middle", [Gate("rx", (0,), (0.3,)), Gate("rz", (1,), (0.3,)), Gate("h", (0,)),
               Gate("cx", (1, 0))],
)
def test_cx_blocked_by_non_commuting_gate(middle: Gate) -> None:
    before = seq(Gate("cx", (0, 1)), middle, Gate("cx", (0, 1)))
    assert SelfInverseCancellation().rewrite(before, 0) is None


def test_reversed_cx_is_not_a_partner() -> None:
    assert SelfInverseCancellation().rewrite(seq(Gate("cx", (0, 1)), Gate("cx", (1, 0))), 0) is None


def test_inverse_rotations_cancel() -> None:
    before = seq(Gate("rz", (0,), (0.7,)), Gate("cx", (0, 1)), Gate("rz", (0,), (-0.7,)))
    after = InverseRotationCancellation().rewrite(before, 0)
    assert after is not None and after.gates == (Gate("cx", (0, 1)),)
    assert_exactly_equal(before, after)


def test_rotations_summing_to_two_pi_cancel_with_phase() -> None:
    before = seq(Gate("ry", (0,), (math.pi,)), Gate("ry", (0,), (math.pi,)))
    after = InverseRotationCancellation().rewrite(before, 0)
    assert after is not None and after.gates == () and after.global_phase == math.pi
    assert_exactly_equal(before, after)


def test_inverse_rotation_requires_cancelling_angles() -> None:
    before = seq(Gate("rx", (0,), (0.7,)), Gate("rx", (0,), (0.2,)))
    assert InverseRotationCancellation().rewrite(before, 0) is None


@pytest.mark.parametrize("name", ["rx", "ry", "rz"])
def test_rotation_fusion(name: str) -> None:
    before = seq(Gate(name, (1,), (0.4,)), Gate("h", (0,)), Gate(name, (1,), (0.5,)))
    after = RotationFusion().rewrite(before, 0)
    assert after is not None
    assert after.gates == (Gate(name, (1,), (pytest.approx(0.9),)), Gate("h", (0,)))
    assert_exactly_equal(before, after)


def test_rotation_fusion_across_cx_target() -> None:
    before = seq(Gate("rx", (1,), (0.4,)), Gate("cx", (0, 1)), Gate("rx", (1,), (0.5,)))
    after = RotationFusion().rewrite(before, 0)
    assert after is not None and len(after.gates) == 2
    assert_exactly_equal(before, after)


def test_different_axes_do_not_fuse() -> None:
    before = seq(Gate("rx", (0,), (0.4,)), Gate("rz", (0,), (0.5,)))
    assert RotationFusion().rewrite(before, 0) is None
