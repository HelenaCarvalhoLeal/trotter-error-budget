"""Operator comparison metrics.

Three complementary notions are provided:

* Frobenius error ||U - V||_F: a matrix distance. It IS sensitive to global
  phase, so two physically identical operators can have a large error.
* Process fidelity |Tr(U^dag V)|^2 / d^2: a value in [0, 1] for unitaries that
  ignores global phase. It is quadratically insensitive to small errors, so a
  fidelity close to 1 alone does not establish exact equivalence.
* Equivalence up to global phase: a yes/no test of whether
  ||U - e^{i phi} V||_F <= atol for the best phase phi. This is the criterion
  for checking that a rewrite preserves circuit semantics.
"""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


def circuit_to_unitary(circuit: QuantumCircuit, big_endian: bool = False) -> np.ndarray:
    """Return the unitary matrix of a measurement-free circuit.

    By default the matrix uses Qiskit's little-endian ordering (qubit 0 is the
    least significant bit). With `big_endian=True` qubit 0 is the most
    significant bit, matching the `np.kron` order of `src.physics`. The global
    phase of the circuit is included.
    """
    operator = Operator(circuit)
    if big_endian:
        operator = operator.reverse_qargs()
    return np.asarray(operator.data)


def frobenius_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Return ||reference - candidate||_F (sensitive to global phase)."""
    _check_shapes(reference, candidate)
    return float(np.linalg.norm(reference - candidate))


def phase_aligned_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Return min over phi of ||reference - e^{i phi} candidate||_F.

    The minimizing phase is phi = arg Tr(candidate^dag reference); when that
    trace is zero every phase gives the same distance.
    """
    _check_shapes(reference, candidate)
    overlap = np.vdot(candidate, reference)  # Tr(candidate^dag reference)
    phase = overlap / abs(overlap) if abs(overlap) > 0 else 1.0
    return frobenius_error(reference, phase * candidate)


def are_equivalent(
    reference: np.ndarray, candidate: np.ndarray, atol: float = 1e-8
) -> bool:
    """Check whether two operators are equal up to a global phase.

    Args:
        reference: Reference square matrix.
        candidate: Matrix to compare, with the same shape.
        atol: Maximum Frobenius norm of the residual after phase alignment.
    """
    return phase_aligned_error(reference, candidate) <= atol


def process_fidelity(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Return |Tr(reference^dag candidate)|^2 / d^2 for two d x d unitaries.

    Unitarity of the inputs is assumed, not checked. Rounding may give values
    that exceed 1 by a few units of machine precision.
    """
    _check_shapes(reference, candidate)
    dimension = reference.shape[0]
    return float(abs(np.vdot(reference, candidate)) ** 2 / dimension**2)


@dataclass(frozen=True)
class EquivalenceReport:
    """Result of comparing two circuits."""

    equivalent: bool
    phase_aligned_error: float
    process_fidelity: float
    atol: float


def compare_circuits(
    original: QuantumCircuit, candidate: QuantumCircuit, atol: float = 1e-8
) -> EquivalenceReport:
    """Compare the unitaries of two circuits up to global phase."""
    reference = circuit_to_unitary(original)
    other = circuit_to_unitary(candidate)
    error = phase_aligned_error(reference, other)
    return EquivalenceReport(
        equivalent=error <= atol,
        phase_aligned_error=error,
        process_fidelity=process_fidelity(reference, other),
        atol=atol,
    )


def observable_error_bound(operator_norm: float, unitary_error: float) -> float:
    """Bound the change of <A> when U is replaced by an equivalent V.

    For any state rho and V phase-aligned with U (a global phase cancels in
    V rho V^dag),

        |Tr(A U rho U^dag) - Tr(A V rho V^dag)| <= ||A||_op ||U rho U^dag - V rho V^dag||_1
                                                <= 2 ||A||_op ||U - V||_op
                                                <= 2 ||A||_op ||U - V||_F.

    So `unitary_error` is a phase-aligned Frobenius error, such as the
    equivalence tolerance 1e-8 or a measured `phase_aligned_error`.
    """
    return 2.0 * operator_norm * unitary_error


def _check_shapes(reference: np.ndarray, candidate: np.ndarray) -> None:
    if reference.shape != candidate.shape:
        raise ValueError(f"shape mismatch: {reference.shape} vs {candidate.shape}")
    if reference.ndim != 2 or reference.shape[0] != reference.shape[1]:
        raise ValueError(f"expected square matrices, got shape {reference.shape}")
