"""Two-spin transverse-field Ising model, in natural units (hbar = 1).

H = -J (Z x Z) - h (X x I + I x X)

The Hamiltonian is symmetric under exchange of the two spins, so its matrix is
the same in the textbook (big-endian) and Qiskit (little-endian) qubit orderings.
Any future asymmetric model must handle that ordering explicitly.
"""

import numpy as np
from scipy.linalg import expm

IDENTITY = np.eye(2, dtype=complex)
PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)
PAULI_Z = np.array([[1, 0], [0, -1]], dtype=complex)


def hamiltonian(J: float, h: float) -> np.ndarray:
    """Return the 4x4 Hamiltonian matrix.

    Args:
        J: Spin-spin coupling strength.
        h: Transverse field strength.
    """
    interaction = np.kron(PAULI_Z, PAULI_Z)
    field = np.kron(PAULI_X, IDENTITY) + np.kron(IDENTITY, PAULI_X)
    return -J * interaction - h * field


def exact_evolution(J: float, h: float, t: float) -> np.ndarray:
    """Return the exact time-evolution operator U(t) = exp(-i H t)."""
    return expm(-1j * hamiltonian(J, h) * t)


def transverse_magnetization() -> np.ndarray:
    """Return m_x = (X1 + X2) / 2, the magnetization per spin along the field."""
    return (np.kron(PAULI_X, IDENTITY) + np.kron(IDENTITY, PAULI_X)) / 2


def longitudinal_magnetization() -> np.ndarray:
    """Return m_z = (Z1 + Z2) / 2, the magnetization per spin along the coupling axis."""
    return (np.kron(PAULI_Z, IDENTITY) + np.kron(IDENTITY, PAULI_Z)) / 2


def zz_correlation() -> np.ndarray:
    """Return Z1 Z2, the nearest-neighbour spin correlation."""
    return np.kron(PAULI_Z, PAULI_Z)
