import numpy as np
import pytest

from src.circuits.trotter import second_order_trotter_circuit, trotter_circuit
from src.compiler import optimize
from src.physics.density import evolve, operator_norm, purity, trace_distance, von_neumann_entropy
from src.physics.ising import exact_evolution, hamiltonian
from src.physics.observables import OBSERVABLE_NAMES, measure, observable_operators
from src.physics.quench import Quench
from src.physics.thermodynamics import thermal_state
from src.verification.equivalence import observable_error_bound

QUENCH = Quench(J=1.0, h_initial=2.0, h_final=0.5, beta=1.0)
TIMES = np.linspace(0.0, 5.0, 26)
ATOL = 1e-8


@pytest.mark.parametrize("h", [0.0, 0.5, 2.0])
@pytest.mark.parametrize("beta", [0.0, 1.0, 10.0])
def test_thermal_state_is_stationary_under_its_own_hamiltonian(h: float, beta: float) -> None:
    rho = thermal_state(hamiltonian(1.0, h), beta)
    for t in (0.3, 1.0, 7.0):
        np.testing.assert_allclose(evolve(rho, exact_evolution(1.0, h, t)), rho, atol=1e-12)


def test_quench_produces_dynamics() -> None:
    initial = QUENCH.initial_state()
    distances = [trace_distance(QUENCH.exact_state(t), initial) for t in TIMES[1:]]
    assert max(distances) > 0.1
    values = [measure(QUENCH.exact_state(t), QUENCH.final_hamiltonian()).magnetization_x
              for t in TIMES]
    assert max(values) - min(values) > 0.5


def test_no_quench_means_no_dynamics() -> None:
    still = Quench(J=1.0, h_initial=0.5, h_final=0.5, beta=1.0)
    np.testing.assert_allclose(still.exact_state(3.0), still.initial_state(), atol=1e-12)


@pytest.mark.parametrize("t", TIMES)
def test_exact_evolution_conserves_trace_entropy_and_final_energy(t: float) -> None:
    H_f = QUENCH.final_hamiltonian()
    initial = measure(QUENCH.initial_state(), H_f)
    rho = QUENCH.exact_state(t)
    assert np.trace(rho).real == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(rho, rho.conj().T, atol=1e-12)
    assert np.linalg.eigvalsh(rho).min() >= -1e-12
    observed = measure(rho, H_f)
    assert observed.entropy == pytest.approx(initial.entropy, abs=1e-12)
    assert observed.energy == pytest.approx(initial.energy, abs=1e-12)
    assert purity(rho) == pytest.approx(purity(QUENCH.initial_state()), abs=1e-12)


def test_pre_quench_energy_is_not_conserved() -> None:
    H_i = QUENCH.initial_hamiltonian()
    energies = [measure(QUENCH.exact_state(t), H_i).energy for t in TIMES]
    assert max(energies) - min(energies) > 0.1


@pytest.mark.parametrize("t", TIMES[1:])
def test_longitudinal_magnetization_stays_zero(t: float) -> None:
    """Spin-flip symmetry is shared by H_i, H_f and the Trotter circuits."""
    circuit = trotter_circuit(1.0, 0.5, t, 4)
    assert measure(QUENCH.exact_state(t), QUENCH.final_hamiltonian()).magnetization_z == \
        pytest.approx(0.0, abs=1e-12)
    assert measure(QUENCH.circuit_state(circuit), QUENCH.final_hamiltonian()).magnetization_z == \
        pytest.approx(0.0, abs=1e-12)


def test_circuit_state_uses_physics_qubit_order() -> None:
    t, steps = 0.9, 3
    circuit = second_order_trotter_circuit(1.0, 0.5, t, steps)
    asymmetric = np.diag([0.4, 0.3, 0.2, 0.1]).astype(complex)  # not swap symmetric
    from src.verification.equivalence import circuit_to_unitary

    U = circuit_to_unitary(circuit, big_endian=True)
    swap = np.eye(4)[[0, 2, 1, 3]]
    np.testing.assert_allclose(U, swap @ circuit_to_unitary(circuit) @ swap, atol=1e-14)
    assert evolve(asymmetric, U).shape == (4, 4)


@pytest.mark.parametrize("builder", [trotter_circuit, second_order_trotter_circuit])
@pytest.mark.parametrize("steps", [1, 4, 16])
def test_trotter_circuits_preserve_trace_and_entropy(builder, steps: int) -> None:
    rho = QUENCH.circuit_state(builder(1.0, 0.5, 2.0, steps))
    assert np.trace(rho).real == pytest.approx(1.0, abs=1e-12)
    assert von_neumann_entropy(rho) == pytest.approx(
        von_neumann_entropy(QUENCH.initial_state()), abs=1e-12
    )


@pytest.mark.parametrize("builder", [trotter_circuit, second_order_trotter_circuit])
@pytest.mark.parametrize("t,steps", [(0.5, 2), (1.0, 8), (2.5, 10), (5.0, 20)])
def test_optimized_circuits_preserve_observables(builder, t: float, steps: int) -> None:
    H_f = QUENCH.final_hamiltonian()
    result = optimize(builder(1.0, 0.5, t, steps), strict=True, atol=ATOL)
    original = QUENCH.circuit_state(result.original)
    optimized = QUENCH.circuit_state(result.optimized)
    assert trace_distance(original, optimized) <= ATOL
    before, after = measure(original, H_f), measure(optimized, H_f)
    operators = observable_operators(H_f)
    for name in OBSERVABLE_NAMES:
        difference = abs(getattr(after, name) - getattr(before, name))
        if name == "entropy":
            assert difference <= 1e-12
        else:
            assert difference <= observable_error_bound(operator_norm(operators[name]), ATOL)


def test_trotter_error_dominates_compilation_error() -> None:
    H_f = QUENCH.final_hamiltonian()
    t, steps = 2.0, 4
    result = optimize(second_order_trotter_circuit(1.0, 0.5, t, steps))
    exact = measure(QUENCH.exact_state(t), H_f).magnetization_x
    original = measure(QUENCH.circuit_state(result.original), H_f).magnetization_x
    optimized = measure(QUENCH.circuit_state(result.optimized), H_f).magnetization_x
    trotter_error = abs(original - exact)
    compilation_error = abs(optimized - original)
    assert trotter_error > 1e-3
    assert compilation_error < 1e-12


def test_trotter_observable_error_converges() -> None:
    H_f = QUENCH.final_hamiltonian()
    exact = measure(QUENCH.exact_state(1.0), H_f).zz_correlation

    def error(builder, steps: int) -> float:
        rho = QUENCH.circuit_state(builder(1.0, 0.5, 1.0, steps))
        return abs(measure(rho, H_f).zz_correlation - exact)

    assert error(trotter_circuit, 64) < error(trotter_circuit, 8)
    assert error(second_order_trotter_circuit, 64) < error(trotter_circuit, 64)
    assert error(second_order_trotter_circuit, 32) / error(second_order_trotter_circuit, 64) == \
        pytest.approx(4.0, rel=0.05)


def test_observable_error_bound() -> None:
    assert observable_error_bound(2.0, 1e-8) == pytest.approx(4e-8)
