import numpy as np
import pytest
from qiskit import QuantumCircuit

from src.physics.ising import exact_evolution
from src.verification.equivalence import (
    are_equivalent,
    circuit_to_unitary,
    frobenius_error,
    process_fidelity,
)

U = exact_evolution(1.0, 0.5, 1.0)


def test_identical_operators_are_equivalent() -> None:
    assert are_equivalent(U, U.copy())
    assert frobenius_error(U, U) == 0.0
    assert process_fidelity(U, U) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("phi", [0.4, np.pi / 2, np.pi, -2.1])
def test_global_phase_is_ignored_by_equivalence_and_fidelity(phi: float) -> None:
    shifted = np.exp(1j * phi) * U
    assert are_equivalent(U, shifted)
    assert process_fidelity(U, shifted) == pytest.approx(1.0, abs=1e-12)
    assert frobenius_error(U, shifted) > 0.1


def test_distinct_operators_are_not_equivalent() -> None:
    other = exact_evolution(1.0, 0.5, 1.1)
    assert not are_equivalent(U, other)
    assert process_fidelity(U, other) < 1.0 - 1e-4


def test_zero_overlap_operators_are_not_equivalent() -> None:
    identity, z = np.eye(2), np.diag([1.0, -1.0])
    assert not are_equivalent(identity, z)
    assert process_fidelity(identity, z) == 0.0


def test_relative_phase_is_not_a_global_phase() -> None:
    assert not are_equivalent(np.eye(2), np.diag([1.0, 1j]))


@pytest.mark.parametrize(
    "metric", [frobenius_error, are_equivalent, process_fidelity]
)
def test_shape_mismatch_is_rejected(metric) -> None:
    with pytest.raises(ValueError):
        metric(np.eye(2), np.eye(4))


def test_circuit_to_unitary_uses_little_endian_order() -> None:
    circuit = QuantumCircuit(2)
    circuit.x(0)
    expected = np.kron(np.eye(2), np.array([[0, 1], [1, 0]]))
    np.testing.assert_allclose(circuit_to_unitary(circuit), expected)


def test_phase_aligned_error_removes_global_phase() -> None:
    from src.verification.equivalence import phase_aligned_error

    assert phase_aligned_error(U, np.exp(0.9j) * U) == pytest.approx(0.0, abs=1e-12)
    other = exact_evolution(1.0, 0.5, 1.1)
    assert phase_aligned_error(U, other) <= frobenius_error(U, other) + 1e-12


def test_compare_circuits_reports_metrics() -> None:
    from src.verification.equivalence import compare_circuits

    a = QuantumCircuit(1)
    a.h(0)
    b = QuantumCircuit(1, global_phase=0.3)
    b.h(0)
    report = compare_circuits(a, b)
    assert report.equivalent and report.atol == 1e-8
    assert report.process_fidelity == pytest.approx(1.0)
    c = QuantumCircuit(1)
    c.x(0)
    assert not compare_circuits(a, c).equivalent


def test_circuit_to_unitary_big_endian_matches_kron_order() -> None:
    circuit = QuantumCircuit(2)
    circuit.x(0)
    expected = np.kron(np.array([[0, 1], [1, 0]]), np.eye(2))
    np.testing.assert_allclose(circuit_to_unitary(circuit, big_endian=True), expected)
