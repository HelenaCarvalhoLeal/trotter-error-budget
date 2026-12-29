import numpy as np
import pytest

from src.physics.ising import exact_evolution, hamiltonian


def test_hamiltonian_is_4x4() -> None:
    assert hamiltonian(1.0, 0.5).shape == (4, 4)


def test_hamiltonian_is_hermitian() -> None:
    H = hamiltonian(1.3, -0.7)
    np.testing.assert_allclose(H, H.conj().T)


def test_hamiltonian_vanishes_without_couplings() -> None:
    np.testing.assert_allclose(hamiltonian(0.0, 0.0), np.zeros((4, 4)))


def test_hamiltonian_matches_explicit_matrix() -> None:
    J, h = 1.0, 0.5
    expected = np.array(
        [[-J, -h, -h, 0], [-h, J, 0, -h], [-h, 0, J, -h], [0, -h, -h, -J]]
    )
    np.testing.assert_allclose(hamiltonian(J, h), expected)


@pytest.mark.parametrize("t", [-0.8, 0.3, 1.0, 5.0])
def test_exact_evolution_is_unitary(t: float) -> None:
    U = exact_evolution(1.0, 0.5, t)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), atol=1e-12)


def test_exact_evolution_at_zero_time_is_identity() -> None:
    np.testing.assert_allclose(exact_evolution(1.0, 0.5, 0.0), np.eye(4), atol=1e-12)


def test_exact_evolution_matches_spectral_decomposition() -> None:
    energies, states = np.linalg.eigh(hamiltonian(1.0, 0.5))
    expected = states @ np.diag(np.exp(-1j * energies * 0.9)) @ states.conj().T
    np.testing.assert_allclose(exact_evolution(1.0, 0.5, 0.9), expected, atol=1e-12)
