"""Canonical ensemble of a finite-dimensional Hamiltonian (hbar = k_B = 1).

    rho(beta) = exp(-beta H) / Z,    Z(beta) = Tr exp(-beta H),    beta = 1 / T.

Everything is computed from the spectral decomposition H = sum_k E_k |k><k|.
Energies are shifted by the ground-state energy E_0 before exponentiating,

    Z = exp(-beta E_0) * sum_k exp(-beta (E_k - E_0)),

so that low temperatures neither overflow nor underflow. beta = inf (T = 0) is
accepted where the limit is finite: the state is then the uniform mixture over
the ground space.
"""

import math
import numpy as np

DEGENERACY_ATOL = 1e-10


def boltzmann_weights(energies: np.ndarray, beta: float) -> np.ndarray:
    """Return occupation probabilities p_k = exp(-beta E_k) / Z of sorted energies."""
    _validate_beta(beta)
    gaps = energies - energies[0]
    if math.isinf(beta):
        weights = (gaps <= DEGENERACY_ATOL).astype(float)
    else:
        weights = np.exp(-beta * gaps)
    return weights / weights.sum()


def log_partition_function(hamiltonian: np.ndarray, beta: float) -> float:
    """Return ln Z(beta) for finite beta >= 0."""
    _validate_beta(beta)
    if math.isinf(beta):
        raise ValueError("ln Z diverges or vanishes at beta = inf")
    energies = np.linalg.eigvalsh(hamiltonian)
    gaps = energies - energies[0]
    return float(-beta * energies[0] + np.log(np.sum(np.exp(-beta * gaps))))


def partition_function(hamiltonian: np.ndarray, beta: float) -> float:
    """Return Z(beta). Raises OverflowError if Z exceeds the float range."""
    return math.exp(log_partition_function(hamiltonian, beta))


def free_energy(hamiltonian: np.ndarray, beta: float) -> float:
    """Return the Helmholtz free energy F = -ln Z / beta for 0 < beta < inf."""
    if beta == 0:
        raise ValueError("F = -T ln Z diverges at beta = 0")
    return -log_partition_function(hamiltonian, beta) / beta


def thermal_state(hamiltonian: np.ndarray, beta: float) -> np.ndarray:
    """Return the Gibbs state rho = exp(-beta H) / Z."""
    energies, states = np.linalg.eigh(hamiltonian)
    probabilities = boltzmann_weights(energies, beta)
    return (states * probabilities) @ states.conj().T


def mean_energy(hamiltonian: np.ndarray, beta: float) -> float:
    """Return U = <H> = sum_k p_k E_k."""
    energies = np.linalg.eigvalsh(hamiltonian)
    return float(np.dot(boltzmann_weights(energies, beta), energies))


def heat_capacity(hamiltonian: np.ndarray, beta: float) -> float:
    """Return C = dU/dT = beta^2 (<H^2> - <H>^2), the energy-fluctuation formula."""
    _validate_beta(beta)
    if math.isinf(beta):
        return 0.0
    energies = np.linalg.eigvalsh(hamiltonian)
    probabilities = boltzmann_weights(energies, beta)
    mean = np.dot(probabilities, energies)
    variance = np.dot(probabilities, (energies - mean) ** 2)
    return float(beta**2 * variance)


def _validate_beta(beta: float) -> None:
    if not isinstance(beta, (int, float, np.floating, np.integer)) or isinstance(beta, bool):
        raise TypeError(f"beta must be a real number, got {type(beta).__name__}")
    if math.isnan(beta) or beta < 0:
        raise ValueError(f"beta must be >= 0, got {beta}")
