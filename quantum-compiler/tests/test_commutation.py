import itertools

import numpy as np
import pytest
from qiskit import QuantumCircuit

from src.compiler.commutation import commute
from src.compiler.ir import Gate, GateSequence, to_qiskit
from src.verification.equivalence import circuit_to_unitary

NUM_QUBITS = 3


def all_gates() -> list[Gate]:
    gates = []
    for q in range(NUM_QUBITS):
        gates += [Gate(n, (q,)) for n in ("x", "y", "z", "h", "id")]
        gates += [Gate(n, (q,), (0.37,)) for n in ("rx", "ry", "rz")]
    for c, t in itertools.permutations(range(NUM_QUBITS), 2):
        gates.append(Gate("cx", (c, t)))
    return gates


def matrix(gate: Gate) -> np.ndarray:
    return circuit_to_unitary(to_qiskit(GateSequence(NUM_QUBITS, (gate,))))


def test_commute_is_sound_for_every_gate_pair() -> None:
    """Whenever commute() says yes, the matrices really commute."""
    claimed = 0
    for a, b in itertools.product(all_gates(), repeat=2):
        if commute(a, b):
            claimed += 1
            A, B = matrix(a), matrix(b)
            np.testing.assert_allclose(A @ B, B @ A, atol=1e-12, err_msg=f"{a} {b}")
    assert claimed > 0


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (Gate("rz", (0,), (0.1,)), Gate("cx", (0, 1)), True),   # Z on control
        (Gate("rx", (1,), (0.1,)), Gate("cx", (0, 1)), True),   # X on target
        (Gate("rx", (0,), (0.1,)), Gate("cx", (0, 1)), False),  # X on control
        (Gate("rz", (1,), (0.1,)), Gate("cx", (0, 1)), False),  # Z on target
        (Gate("cx", (0, 1)), Gate("cx", (0, 2)), True),         # shared control
        (Gate("cx", (0, 2)), Gate("cx", (1, 2)), True),         # shared target
        (Gate("cx", (0, 1)), Gate("cx", (1, 0)), False),
        (Gate("h", (0,)), Gate("h", (0,)), False),              # H not classified
        (Gate("h", (0,)), Gate("x", (1,)), True),               # disjoint
    ],
)
def test_known_cases(a: Gate, b: Gate, expected: bool) -> None:
    assert commute(a, b) is expected
