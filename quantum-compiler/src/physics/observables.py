"""Physical observables of the two-spin Ising model."""

from dataclasses import dataclass, fields

import numpy as np

from src.physics.density import expectation, von_neumann_entropy
from src.physics.ising import (
    longitudinal_magnetization,
    transverse_magnetization,
    zz_correlation,
)


@dataclass(frozen=True)
class IsingObservables:
    """Expectation values of one state.

    `energy` is measured with the Hamiltonian passed to `measure` (after a
    quench, the post-quench Hamiltonian).
    """

    energy: float
    entropy: float
    magnetization_x: float
    magnetization_z: float
    zz_correlation: float


OBSERVABLE_NAMES: tuple[str, ...] = tuple(f.name for f in fields(IsingObservables))


def measure(rho: np.ndarray, hamiltonian: np.ndarray) -> IsingObservables:
    """Return energy, entropy, magnetizations and ZZ correlation of `rho`."""
    return IsingObservables(
        energy=expectation(rho, hamiltonian),
        entropy=von_neumann_entropy(rho),
        magnetization_x=expectation(rho, transverse_magnetization()),
        magnetization_z=expectation(rho, longitudinal_magnetization()),
        zz_correlation=expectation(rho, zz_correlation()),
    )


def observable_operators(hamiltonian: np.ndarray) -> dict[str, np.ndarray]:
    """Return the operator behind each linear observable (entropy excluded)."""
    return {
        "energy": hamiltonian,
        "magnetization_x": transverse_magnetization(),
        "magnetization_z": longitudinal_magnetization(),
        "zz_correlation": zz_correlation(),
    }
