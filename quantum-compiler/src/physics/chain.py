"""Sparse operators of the transverse-field Ising chain (qubit 0 = least significant bit).

This is Qiskit's little-endian order, so `Statevector.evolve(circuit)` and the
operators here act on the same vector without reordering. (`src.physics.ising`
uses the opposite, np.kron order for the two-spin case.)
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from src.circuits.chain import chain_bonds

_PAULI = {
    "X": sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex)),
    "Z": sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex)),
}


def pauli_string(num_spins: int, paulis: dict[int, str]) -> sp.csr_matrix:
    """Tensor product with the given Pauli on the listed qubits, identity elsewhere."""
    result = sp.identity(1, dtype=complex, format="csr")
    for qubit in reversed(range(num_spins)):  # most significant factor first
        factor = _PAULI[paulis[qubit]] if qubit in paulis else sp.identity(2, dtype=complex, format="csr")
        result = sp.kron(result, factor, format="csr")
    return result


def interaction_term(num_spins: int, periodic: bool = False) -> sp.csr_matrix:
    """sum over bonds of Z_i Z_j."""
    return sum(pauli_string(num_spins, {i: "Z", j: "Z"}) for i, j in chain_bonds(num_spins, periodic))


def field_term(num_spins: int) -> sp.csr_matrix:
    """sum_i X_i."""
    return sum(pauli_string(num_spins, {i: "X"}) for i in range(num_spins))


def chain_hamiltonian(num_spins: int, J: float, h: float, periodic: bool = False) -> sp.csr_matrix:
    return -J * interaction_term(num_spins, periodic) - h * field_term(num_spins)


def zero_state(num_spins: int) -> np.ndarray:
    """|0...0>, the fully polarized state along +z."""
    state = np.zeros(2**num_spins, dtype=complex)
    state[0] = 1.0
    return state


def exact_state(state: np.ndarray, hamiltonian: sp.spmatrix, t: float) -> np.ndarray:
    """exp(-i H t) |state>, by the sparse Krylov/Taylor action (no dense matrix)."""
    return expm_multiply(-1j * t * hamiltonian, state)


def operator_norm_sparse(operator: sp.spmatrix) -> float:
    """Largest |eigenvalue| of a Hermitian sparse operator (Lanczos), or of a dense one for small sizes."""
    if operator.shape[0] <= 64:
        return float(np.max(np.abs(np.linalg.eigvalsh(operator.toarray()))))
    from scipy.sparse.linalg import eigsh

    top = eigsh(operator, k=1, which="LA", return_eigenvectors=False)[0]
    bottom = eigsh(operator, k=1, which="SA", return_eigenvectors=False)[0]
    return float(max(abs(top), abs(bottom)))


def commutator_norm(first: sp.spmatrix, second: sp.spmatrix) -> float:
    """||[X, Y]||_op for Hermitian X, Y; the commutator is anti-Hermitian, so i[X, Y] is Hermitian."""
    return operator_norm_sparse(1j * (first @ second - second @ first))
