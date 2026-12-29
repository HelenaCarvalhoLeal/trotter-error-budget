"""Baseline tools return equivalent circuits; the known N = 2 resynthesis and N >= 3 parity hold."""

import pytest

from experiments.baseline_comparison import TOOLS, evaluate
from src.circuits.chain import chain_trotter_circuit


@pytest.mark.parametrize("tool", TOOLS)
def test_every_tool_preserves_the_unitary(tool):
    circuit = chain_trotter_circuit(3, 1.0, 0.5, 1.0, 4, 2)
    row = evaluate(tool, circuit, 3, False, 2, 4)
    assert row.random_state_error < 1e-8
    assert row.dense_phase_aligned_error < 1e-8


def test_two_spin_circuit_is_resynthesized_by_qiskit_o3_only():
    circuit = chain_trotter_circuit(2, 1.0, 0.5, 1.0, 8, 1)
    assert evaluate("qiskit_O3", circuit, 2, False, 1, 8).cx_after <= 3
    assert evaluate("ours", circuit, 2, False, 1, 8).cx_after == 16


def test_local_baselines_match_ours_on_a_chain():
    circuit = chain_trotter_circuit(4, 1.0, 0.5, 1.0, 8, 2)
    ours = evaluate("ours", circuit, 4, False, 2, 8)
    for tool in ("qiskit_O1", "qiskit_O3", "tket_full"):
        other = evaluate(tool, circuit, 4, False, 2, 8)
        assert (other.gates_after, other.cx_after) == (ours.gates_after, ours.cx_after)
