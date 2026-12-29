"""Thermal quantum quench of the two-spin Ising model.

At t = 0 the system is in equilibrium with H_i = H(J, h_initial) at inverse
temperature beta. The field is then switched suddenly to h_final and the state
evolves unitarily under H_f = H(J, h_final):

    rho(0) = exp(-beta H_i) / Z_i,    rho(t) = U(t) rho(0) U(t)^dag,
    U(t) = exp(-i H_f t).

Without the quench (h_final = h_initial) rho(0) commutes with U(t) and nothing
evolves. With it, rho(0) is not diagonal in the eigenbasis of H_f and the
observables oscillate. Tr rho, the entropy and <H_f> are conserved.
"""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit

from src.physics.density import evolve
from src.physics.ising import exact_evolution, hamiltonian
from src.physics.thermodynamics import thermal_state
from src.verification.equivalence import circuit_to_unitary


@dataclass(frozen=True)
class Quench:
    """Sudden change of the transverse field from h_initial to h_final."""

    J: float
    h_initial: float
    h_final: float
    beta: float

    def initial_hamiltonian(self) -> np.ndarray:
        return hamiltonian(self.J, self.h_initial)

    def final_hamiltonian(self) -> np.ndarray:
        return hamiltonian(self.J, self.h_final)

    def initial_state(self) -> np.ndarray:
        """Gibbs state of the pre-quench Hamiltonian."""
        return thermal_state(self.initial_hamiltonian(), self.beta)

    def exact_state(self, t: float) -> np.ndarray:
        """rho(t) under the exact post-quench evolution."""
        return evolve(self.initial_state(), exact_evolution(self.J, self.h_final, t))

    def circuit_state(self, circuit: QuantumCircuit) -> np.ndarray:
        """rho evolved by a circuit's unitary (in the physics qubit order)."""
        return evolve(self.initial_state(), circuit_to_unitary(circuit, big_endian=True))
