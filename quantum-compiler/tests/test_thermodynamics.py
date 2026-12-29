import math

import numpy as np
import pytest
from scipy.linalg import expm

from src.physics.density import purity, von_neumann_entropy
from src.physics.ising import hamiltonian, longitudinal_magnetization, transverse_magnetization
from src.physics.observables import measure
from src.physics.thermodynamics import (
    free_energy,
    heat_capacity,
    log_partition_function,
    mean_energy,
    partition_function,
    thermal_state,
)

J = 1.0
FIELDS = [0.25, 0.5, 1.0, 2.0]
BETAS = [0.0, 0.1, 1.0, 10.0, 100.0]


def analytic_partition_function(J: float, h: float, beta: float) -> float:
    """Spectrum {+-J, +-sqrt(J^2 + 4 h^2)} gives Z = 2 cosh(beta J) + 2 cosh(beta L)."""
    gap = math.sqrt(J**2 + 4 * h**2)
    return 2 * math.cosh(beta * J) + 2 * math.cosh(beta * gap)


def analytic_energy(J: float, h: float, beta: float) -> float:
    gap = math.sqrt(J**2 + 4 * h**2)
    numerator = J * math.sinh(beta * J) + gap * math.sinh(beta * gap)
    return -numerator / (math.cosh(beta * J) + math.cosh(beta * gap))


@pytest.mark.parametrize("h", FIELDS)
@pytest.mark.parametrize("beta", BETAS + [math.inf])
def test_thermal_state_is_a_density_matrix(h: float, beta: float) -> None:
    rho = thermal_state(hamiltonian(J, h), beta)
    assert np.trace(rho) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(rho, rho.conj().T, atol=1e-14)
    assert np.linalg.eigvalsh(rho).min() >= -1e-14


@pytest.mark.parametrize("h", FIELDS)
@pytest.mark.parametrize("beta", [0.0, 0.3, 1.0, 4.0])
def test_thermal_state_matches_matrix_exponential(h: float, beta: float) -> None:
    H = hamiltonian(J, h)
    expected = expm(-beta * H)
    expected /= np.trace(expected)
    np.testing.assert_allclose(thermal_state(H, beta), expected, atol=1e-12)


@pytest.mark.parametrize("h", FIELDS)
@pytest.mark.parametrize("beta", [0.0, 0.3, 1.0, 4.0, 20.0])
def test_partition_function_and_energy_match_analytic(h: float, beta: float) -> None:
    H = hamiltonian(J, h)
    assert partition_function(H, beta) == pytest.approx(analytic_partition_function(J, h, beta))
    assert mean_energy(H, beta) == pytest.approx(analytic_energy(J, h, beta), abs=1e-12)
    assert measure(thermal_state(H, beta), H).energy == pytest.approx(mean_energy(H, beta))


def test_low_temperature_does_not_overflow() -> None:
    H = hamiltonian(J, 2.0)
    assert log_partition_function(H, 1e4) == pytest.approx(1e4 * math.sqrt(17))
    assert np.isfinite(thermal_state(H, 1e4)).all()


@pytest.mark.parametrize("h", FIELDS)
@pytest.mark.parametrize("beta", [0.2, 1.0, 5.0])
def test_thermodynamic_identities(h: float, beta: float) -> None:
    """S = beta (U - F), and C = dU/dT from the fluctuation formula."""
    H = hamiltonian(J, h)
    entropy = von_neumann_entropy(thermal_state(H, beta))
    assert entropy == pytest.approx(beta * (mean_energy(H, beta) - free_energy(H, beta)))
    T, dT = 1 / beta, 1e-5
    derivative = (mean_energy(H, 1 / (T + dT)) - mean_energy(H, 1 / (T - dT))) / (2 * dT)
    assert heat_capacity(H, beta) == pytest.approx(derivative, rel=1e-6)


@pytest.mark.parametrize("h", FIELDS)
def test_infinite_temperature_limit(h: float) -> None:
    H = hamiltonian(J, h)
    rho = thermal_state(H, 0.0)
    np.testing.assert_allclose(rho, np.eye(4) / 4, atol=1e-15)
    obs = measure(rho, H)
    assert obs.entropy == pytest.approx(math.log(4))
    assert obs.energy == pytest.approx(0.0, abs=1e-15)  # Tr H = 0
    assert obs.magnetization_x == pytest.approx(0.0, abs=1e-15)
    assert heat_capacity(H, 0.0) == 0.0
    assert partition_function(H, 0.0) == pytest.approx(4.0)
    # High-T expansion: C ~ beta^2 Tr(H^2) / 4.
    beta = 1e-3
    expected = beta**2 * np.trace(H @ H).real / 4
    assert heat_capacity(H, beta) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("h", FIELDS)
def test_zero_temperature_limit(h: float) -> None:
    H = hamiltonian(J, h)
    energies, states = np.linalg.eigh(H)
    ground = np.outer(states[:, 0], states[:, 0].conj())
    # Finite beta must satisfy beta * gap >> 1; the smallest gap (h = 0.25) is ~0.118.
    for beta in (math.inf, 1000.0):
        rho = thermal_state(H, beta)
        np.testing.assert_allclose(rho, ground, atol=1e-12)
        assert purity(rho) == pytest.approx(1.0)
        assert von_neumann_entropy(rho) == pytest.approx(0.0, abs=1e-12)
        assert mean_energy(H, beta) == pytest.approx(-math.sqrt(J**2 + 4 * h**2))
        assert heat_capacity(H, beta) == pytest.approx(0.0, abs=1e-12)


def test_degenerate_ground_state_has_residual_entropy() -> None:
    """With h = 0 the ground space {|00>, |11>} is twofold degenerate: S(0) = ln 2."""
    H = hamiltonian(J, 0.0)
    assert von_neumann_entropy(thermal_state(H, math.inf)) == pytest.approx(math.log(2))
    assert von_neumann_entropy(thermal_state(H, 100.0)) == pytest.approx(math.log(2))


@pytest.mark.parametrize("h", FIELDS)
def test_energy_and_entropy_increase_with_temperature(h: float) -> None:
    H = hamiltonian(J, h)
    temperatures = np.logspace(-2, 2, 40)
    energies = [mean_energy(H, 1 / T) for T in temperatures]
    entropies = [von_neumann_entropy(thermal_state(H, 1 / T)) for T in temperatures]
    assert np.all(np.diff(energies) >= -1e-12)
    assert np.all(np.diff(entropies) >= -1e-12)
    assert heat_capacity(H, 1.0) > 0


@pytest.mark.parametrize("h", FIELDS)
@pytest.mark.parametrize("beta", [0.0, 1.0, 10.0, math.inf])
def test_longitudinal_magnetization_vanishes_by_symmetry(h: float, beta: float) -> None:
    """X1 X2 flips both spins and commutes with H, so <m_z> = 0 at equilibrium."""
    rho = thermal_state(hamiltonian(J, h), beta)
    assert np.trace(rho @ longitudinal_magnetization()).real == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("h", FIELDS)
def test_transverse_magnetization_aligns_with_field_and_decays(h: float) -> None:
    H = hamiltonian(J, h)
    values = [np.trace(thermal_state(H, 1 / T) @ transverse_magnetization()).real
              for T in np.logspace(-2, 2, 40)]
    assert all(0 < v <= 1 for v in values)
    assert np.all(np.diff(values) <= 1e-12)


@pytest.mark.parametrize("beta", [-1.0, math.nan])
def test_invalid_beta_is_rejected(beta: float) -> None:
    with pytest.raises(ValueError):
        thermal_state(hamiltonian(J, 0.5), beta)


def test_unbounded_quantities_reject_limits() -> None:
    H = hamiltonian(J, 0.5)
    with pytest.raises(ValueError):
        log_partition_function(H, math.inf)
    with pytest.raises(ValueError):
        free_energy(H, 0.0)
