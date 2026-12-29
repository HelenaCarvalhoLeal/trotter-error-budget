import numpy as np
import pytest
from scipy.linalg import expm

from src.circuits.trotter import trotter_circuit
from src.physics.ising import exact_evolution, hamiltonian
from src.verification.equivalence import circuit_to_unitary, frobenius_error

J, H_FIELD, T = 1.0, 0.5, 1.0
STEPS = [1, 2, 4, 8, 16, 32, 64]


def test_circuit_has_two_qubits() -> None:
    assert trotter_circuit(J, H_FIELD, T, 3).num_qubits == 2


@pytest.mark.parametrize("steps", [0, -1])
def test_rejects_non_positive_steps(steps: int) -> None:
    with pytest.raises(ValueError):
        trotter_circuit(J, H_FIELD, T, steps)


@pytest.mark.parametrize("steps", [1.5, 2.0, "2", None, True])
def test_rejects_non_integer_steps(steps: object) -> None:
    with pytest.raises(TypeError):
        trotter_circuit(J, H_FIELD, T, steps)


def test_accepts_numpy_integer_steps() -> None:
    assert len(trotter_circuit(J, H_FIELD, T, np.int64(2)).data) == 10


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_rejects_non_finite_parameters(bad: float) -> None:
    for args in [(bad, H_FIELD, T), (J, bad, T), (J, H_FIELD, bad)]:
        with pytest.raises(ValueError):
            trotter_circuit(*args, steps=1)


@pytest.mark.parametrize("steps", STEPS)
def test_gate_counts_and_depth(steps: int) -> None:
    circuit = trotter_circuit(J, H_FIELD, T, steps)
    assert dict(circuit.count_ops()) == {
        "cx": 2 * steps,
        "rz": steps,
        "rx": 2 * steps,
    }
    assert circuit.size() == 5 * steps
    assert circuit.depth() == 4 * steps


def test_zero_couplings_keep_the_baseline_structure() -> None:
    assert trotter_circuit(0.0, 0.0, T, 2).size() == 10


@pytest.mark.parametrize("coupling,field", [(0.0, 0.5), (1.0, 0.0), (-0.7, 0.0)])
@pytest.mark.parametrize("steps", [1, 3])
def test_exact_when_terms_commute(coupling: float, field: float, steps: int) -> None:
    unitary = circuit_to_unitary(trotter_circuit(coupling, field, T, steps))
    # Strict comparison, including global phase.
    np.testing.assert_allclose(
        unitary, exact_evolution(coupling, field, T), atol=1e-10
    )


def test_single_step_matches_operator_product() -> None:
    """Pin down signs, angles and ordering: interaction first, then field."""
    dt = 0.37
    interaction = expm(-1j * hamiltonian(J, 0.0) * dt)
    field = expm(-1j * hamiltonian(0.0, H_FIELD) * dt)
    unitary = circuit_to_unitary(trotter_circuit(J, H_FIELD, dt, 1))
    np.testing.assert_allclose(unitary, field @ interaction, atol=1e-12)


def test_converges_to_exact_evolution_at_first_order() -> None:
    exact = exact_evolution(J, H_FIELD, T)
    errors = [
        frobenius_error(exact, circuit_to_unitary(trotter_circuit(J, H_FIELD, T, n)))
        for n in STEPS
    ]
    assert all(later < earlier for earlier, later in zip(errors, errors[1:]))
    assert errors[-2] / errors[-1] == pytest.approx(2.0, rel=0.01)
