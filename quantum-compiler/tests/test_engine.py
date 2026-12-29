import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest
from qiskit import QuantumCircuit

from src.circuits.synthetic import SYNTHETIC_CIRCUITS, random_circuit
from src.circuits.trotter import second_order_trotter_circuit, trotter_circuit
from src.compiler import CostWeights, EquivalenceError, RewriteRule, optimize
from src.compiler.cost import circuit_cost
from src.compiler.ir import GateSequence, UnsupportedGateError, from_qiskit, to_qiskit
from src.compiler.rules import DEFAULT_RULES
from src.verification.equivalence import circuit_to_unitary

EXPECTED_GATES_AFTER = {
    "self_inverse_pairs": 0,
    "rotation_fusion": 3,
    "inverse_rotations": 0,
    "null_gates": 1,
    "commutation_through_cx": 2,
    "blocked_by_noncommuting": 7,
}


@pytest.mark.parametrize("name,expected", EXPECTED_GATES_AFTER.items())
def test_synthetic_circuits_reach_known_optimum(name: str, expected: int) -> None:
    result = optimize(SYNTHETIC_CIRCUITS[name](), strict=True)
    assert result.optimized_cost.gates == expected
    assert result.converged


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("num_qubits", [2, 3])
def test_random_circuits_stay_equivalent(seed: int, num_qubits: int) -> None:
    result = optimize(random_circuit(num_qubits, 40, seed))
    assert result.verification is not None and result.verification.equivalent
    assert result.optimized_cost.value <= result.original_cost.value
    # Global phase is tracked, so even the strict comparison holds.
    np.testing.assert_allclose(
        circuit_to_unitary(result.optimized), circuit_to_unitary(result.original), atol=1e-10
    )


def test_optimization_is_deterministic_and_a_fixed_point() -> None:
    circuit = random_circuit(3, 80, seed=3)
    first, second = optimize(circuit), optimize(circuit)
    assert first.optimized == second.optimized
    again = optimize(first.optimized)
    assert again.optimized_cost == first.optimized_cost
    assert sum(again.rule_counts.values()) == 0


def test_input_circuit_is_not_modified() -> None:
    circuit = SYNTHETIC_CIRCUITS["self_inverse_pairs"]()
    snapshot = circuit.copy()
    result = optimize(circuit)
    assert circuit == snapshot and result.original == snapshot
    assert len(result.optimized.data) == 0


def test_rule_counts_and_iterations_are_reported() -> None:
    result = optimize(SYNTHETIC_CIRCUITS["commutation_through_cx"]())
    assert dict(result.rule_counts) == {
        "null_gate_removal": 0,
        "self_inverse_cancellation": 1,
        "inverse_rotation_cancellation": 0,
        "rotation_fusion": 2,
    }
    assert result.iterations == 2 and result.converged
    assert result.runtime_seconds >= 0


def test_iteration_limit_is_reported() -> None:
    result = optimize(random_circuit(2, 60, seed=7), max_iterations=1)
    assert result.iterations == 1 and not result.converged
    with pytest.raises(ValueError):
        optimize(QuantumCircuit(1), max_iterations=0)


@dataclass(frozen=True)
class DropFirstGate(RewriteRule):
    """A deliberately wrong rule, to check that failures are reported."""

    name: ClassVar[str] = "drop_first_gate"

    def rewrite(self, circuit: GateSequence, index: int) -> GateSequence | None:
        return circuit.with_gates(list(circuit.gates[1:])) if index == 0 else None


def test_custom_rules_are_supported_and_failures_reported() -> None:
    circuit = QuantumCircuit(1)
    circuit.h(0)
    result = optimize(circuit, rules=[DropFirstGate()])
    assert result.rule_counts == {"drop_first_gate": 1}
    assert result.verification is not None and not result.verification.equivalent
    assert len(result.original.data) == 1  # original preserved
    with pytest.raises(EquivalenceError):
        optimize(circuit, rules=[DropFirstGate()], strict=True)


def test_rewrites_that_do_not_lower_cost_are_rejected() -> None:
    @dataclass(frozen=True)
    class Identity(RewriteRule):
        name: ClassVar[str] = "identity"

        def rewrite(self, circuit: GateSequence, index: int) -> GateSequence | None:
            return circuit

    result = optimize(random_circuit(2, 10, seed=1), rules=[Identity()])
    assert result.rule_counts == {"identity": 0} and result.converged


def test_cost_weights() -> None:
    cost = circuit_cost(from_qiskit(trotter_circuit(1.0, 0.5, 1.0, 1)), CostWeights(1, 9, 1))
    assert (cost.gates, cost.two_qubit_gates, cost.depth, cost.value) == (5, 2, 4, 27.0)


@pytest.mark.parametrize("seed", range(5))
def test_depth_matches_qiskit(seed: int) -> None:
    circuit = random_circuit(3, 50, seed)
    assert circuit_cost(from_qiskit(circuit)).depth == circuit.depth()


def test_ir_round_trip_keeps_gates_and_phase() -> None:
    circuit = random_circuit(3, 30, seed=2)
    circuit.global_phase = 0.4
    assert to_qiskit(from_qiskit(circuit)) == circuit


def test_unsupported_gates_are_rejected() -> None:
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    with pytest.raises(UnsupportedGateError):
        optimize(circuit)


@pytest.mark.parametrize("steps", [1, 2, 8, 64])
def test_first_order_trotter_is_left_unchanged(steps: int) -> None:
    result = optimize(trotter_circuit(1.0, 0.5, 1.0, steps))
    assert result.optimized_cost == result.original_cost
    assert result.optimized == result.original


@pytest.mark.parametrize("steps", [1, 2, 8, 64])
def test_second_order_trotter_merges_half_steps(steps: int) -> None:
    result = optimize(second_order_trotter_circuit(1.0, 0.5, 1.0, steps), strict=True)
    assert result.optimized_cost.gates == 5 * steps + 2
    assert result.optimized_cost.two_qubit_gates == 2 * steps
    assert result.optimized_cost.depth == 4 * steps + 1
    assert result.rule_counts["rotation_fusion"] == 2 * (steps - 1)


def test_degenerate_trotter_circuits_collapse() -> None:
    """J = 0 or h = 0 are genuine (not artificial) optimization opportunities."""
    field_only = optimize(trotter_circuit(0.0, 0.5, 1.0, 8), strict=True)
    assert [g.operation.name for g in field_only.optimized.data] == ["rx", "rx"]
    coupling_only = optimize(trotter_circuit(1.0, 0.0, 1.0, 8), strict=True)
    assert [g.operation.name for g in coupling_only.optimized.data] == ["cx", "rz", "cx"]
    assert math.isclose(coupling_only.optimized.data[1].operation.params[0], -2.0)


def test_default_rule_order() -> None:
    assert [rule.name for rule in DEFAULT_RULES] == [
        "null_gate_removal",
        "self_inverse_cancellation",
        "inverse_rotation_cancellation",
        "rotation_fusion",
    ]
