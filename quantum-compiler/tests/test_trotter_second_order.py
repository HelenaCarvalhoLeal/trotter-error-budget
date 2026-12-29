import numpy as np
import pytest
from scipy.linalg import expm

from src.circuits.trotter import second_order_trotter_circuit, trotter_circuit
from src.physics.ising import exact_evolution, hamiltonian
from src.verification.equivalence import circuit_to_unitary, frobenius_error

J, H_FIELD, T = 1.0, 0.5, 1.0
STEPS = [1, 2, 4, 8, 16, 32, 64]


def error(steps: int, builder=second_order_trotter_circuit) -> float:
    unitary = circuit_to_unitary(builder(J, H_FIELD, T, steps))
    return frobenius_error(exact_evolution(J, H_FIELD, T), unitary)


@pytest.mark.parametrize("steps", STEPS)
def test_structure(steps: int) -> None:
    circuit = second_order_trotter_circuit(J, H_FIELD, T, steps)
    assert circuit.num_qubits == 2
    assert dict(circuit.count_ops()) == {"rx": 4 * steps, "cx": 2 * steps, "rz": steps}
    assert circuit.depth() == 5 * steps


def test_half_steps_are_kept_separate() -> None:
    names = [i.operation.name for i in second_order_trotter_circuit(J, H_FIELD, T, 2).data]
    assert names[5:9] == ["rx", "rx", "rx", "rx"]


def test_single_step_is_symmetric_product() -> None:
    dt = 0.37
    half_field = expm(-1j * hamiltonian(0.0, H_FIELD) * dt / 2)
    interaction = expm(-1j * hamiltonian(J, 0.0) * dt)
    unitary = circuit_to_unitary(second_order_trotter_circuit(J, H_FIELD, dt, 1))
    np.testing.assert_allclose(unitary, half_field @ interaction @ half_field, atol=1e-12)


@pytest.mark.parametrize("coupling,field", [(0.0, 0.5), (1.0, 0.0)])
def test_exact_when_terms_commute(coupling: float, field: float) -> None:
    unitary = circuit_to_unitary(second_order_trotter_circuit(coupling, field, T, 3))
    np.testing.assert_allclose(unitary, exact_evolution(coupling, field, T), atol=1e-10)


def test_converges_at_second_order() -> None:
    errors = [error(n) for n in STEPS]
    assert all(later < earlier for earlier, later in zip(errors, errors[1:]))
    assert errors[-2] / errors[-1] == pytest.approx(4.0, rel=0.01)


@pytest.mark.parametrize("steps", STEPS)
def test_more_accurate_than_first_order(steps: int) -> None:
    assert error(steps) < error(steps, trotter_circuit)


@pytest.mark.parametrize("steps", [0, -2])
def test_rejects_invalid_steps(steps: int) -> None:
    with pytest.raises(ValueError):
        second_order_trotter_circuit(J, H_FIELD, T, steps)
    with pytest.raises(TypeError):
        second_order_trotter_circuit(J, H_FIELD, T, 1.5)
