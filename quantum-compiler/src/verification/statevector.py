"""Equivalence checks that never build a 2^N x 2^N matrix.

Two circuits are compared on random product-free (Haar) input states. A pair
of unitaries U, V with U != e^{i phi} V is detected by a random state with
probability one, but a finite sample gives *evidence*, not a proof: these
checks are labelled "random-state agreement" in the experiments, never
"verified". The error returned is min over phi of || U|psi> - e^{i phi} V|psi> ||
(computed from the difference vector), which lower-bounds the phase-aligned
operator error ||U - V||_op on that state.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def haar_random_vector(num_qubits: int, rng: np.random.Generator) -> np.ndarray:
    vector = rng.normal(size=2**num_qubits) + 1j * rng.normal(size=2**num_qubits)
    return vector / np.linalg.norm(vector)


def apply_circuit(circuit: QuantumCircuit, state: np.ndarray) -> np.ndarray:
    """Return U|state> (qubit 0 = least significant bit)."""
    return np.asarray(Statevector(state).evolve(circuit).data)


def phase_aligned_state_error(first: np.ndarray, second: np.ndarray) -> float:
    # Direct difference, not sqrt(2 - 2|overlap|): that form turns 1e-16 rounding into 1e-8.
    overlap = np.vdot(second, first)  # <second|first>
    phase = overlap / abs(overlap) if abs(overlap) > 0 else 1.0
    return float(np.linalg.norm(first - phase * second))


def random_state_agreement(
    first: QuantumCircuit, second: QuantumCircuit, samples: int = 4, seed: int = 0
) -> float:
    """Largest phase-aligned state error over `samples` Haar-random inputs."""
    if first.num_qubits != second.num_qubits:
        raise ValueError("circuits act on different numbers of qubits")
    rng = np.random.default_rng(seed)
    errors = []
    for _ in range(samples):
        state = haar_random_vector(first.num_qubits, rng)
        errors.append(phase_aligned_state_error(apply_circuit(first, state), apply_circuit(second, state)))
    return max(errors)
