"""Generic density-matrix utilities (natural units, k_B = 1)."""

import numpy as np

EIGENVALUE_CUTOFF = 1e-15


def evolve(rho: np.ndarray, unitary: np.ndarray) -> np.ndarray:
    """Return U rho U^dag. A global phase of U has no effect."""
    return unitary @ rho @ unitary.conj().T


def expectation(rho: np.ndarray, operator: np.ndarray) -> float:
    """Return Tr(rho A) for a Hermitian operator A (the real part)."""
    return float(np.real(np.trace(rho @ operator)))


def von_neumann_entropy(rho: np.ndarray) -> float:
    """Return S = -Tr(rho ln rho), in nats.

    Eigenvalues below `EIGENVALUE_CUTOFF` (including tiny negative rounding
    errors) are treated as zero, using p ln p -> 0.
    """
    probabilities = np.linalg.eigvalsh(rho)
    probabilities = probabilities[probabilities > EIGENVALUE_CUTOFF]
    return float(-np.sum(probabilities * np.log(probabilities)))


def purity(rho: np.ndarray) -> float:
    """Return Tr(rho^2): 1 for a pure state, 1/d for the maximally mixed state."""
    return float(np.real(np.trace(rho @ rho)))


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Return D = (1/2) ||rho - sigma||_1, the half sum of |eigenvalues|."""
    return float(0.5 * np.sum(np.abs(np.linalg.eigvalsh(rho - sigma))))


def operator_norm(operator: np.ndarray) -> float:
    """Return the largest singular value ||A||_op."""
    return float(np.linalg.norm(operator, 2))
