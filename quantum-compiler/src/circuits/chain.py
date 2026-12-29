"""Trotter circuits for the transverse-field Ising chain on N spins.

    H = -J sum_{bonds (i,j)} Z_i Z_j - h sum_i X_i

with open (N - 1 bonds) or periodic (N bonds, N >= 3) boundary conditions. All
Z Z terms commute with each other, and so do all X terms, so the Trotter error
depends only on the split H = A + F, A the interaction, F the field. The *order*
in which bonds are emitted inside the interaction layer does not change the
operator, only which gates are adjacent, and therefore what a local optimizer
can see.

For N = 2 and an open chain the circuits equal `src.circuits.trotter`.
"""

from qiskit import QuantumCircuit

from src.circuits.trotter import _validate_parameters

BOND_ORDERS = ("sequential", "even_odd")


def chain_bonds(num_spins: int, periodic: bool = False, bond_order: str = "sequential") -> list[tuple[int, int]]:
    """Return the bonds of the chain in emission order.

    `sequential`: (0,1), (1,2), ...; `even_odd`: bonds with even index first,
    then odd index (the usual two-colouring that shortens the depth).
    """
    _validate_chain(num_spins, periodic, bond_order)
    count = num_spins if periodic else num_spins - 1
    bonds = [(i, (i + 1) % num_spins) for i in range(count)]
    if bond_order == "even_odd":
        bonds = bonds[0::2] + bonds[1::2]
    return bonds


def chain_trotter_circuit(
    num_spins: int,
    J: float,
    h: float,
    t: float,
    steps: int,
    order: int = 1,
    periodic: bool = False,
    bond_order: str = "sequential",
) -> QuantumCircuit:
    """Build the Trotter circuit of exp(-i H t) for the Ising chain.

    order 1: per step, interaction then field (as in `trotter_circuit`).
    order 2: per step, half field, interaction, half field (Strang); boundary
    half steps are emitted separately, left to the optimizer to merge.
    """
    _validate_parameters(J, h, t, steps)
    _validate_chain(num_spins, periodic, bond_order)
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order}")
    dt = t / steps
    bonds = chain_bonds(num_spins, periodic, bond_order)
    circuit = QuantumCircuit(num_spins)
    for _ in range(steps):
        if order == 2:
            _field(circuit, num_spins, h, dt / 2)
        for i, j in bonds:
            circuit.cx(i, j)
            circuit.rz(-2 * J * dt, j)
            circuit.cx(i, j)
        _field(circuit, num_spins, h, dt / 2 if order == 2 else dt)
    return circuit


def _field(circuit: QuantumCircuit, num_spins: int, h: float, dt: float) -> None:
    for qubit in range(num_spins):
        circuit.rx(-2 * h * dt, qubit)


def _validate_chain(num_spins: int, periodic: bool, bond_order: str) -> None:
    if num_spins < 2:
        raise ValueError(f"num_spins must be at least 2, got {num_spins}")
    if periodic and num_spins < 3:
        raise ValueError("a periodic chain needs at least 3 spins (N = 2 would repeat the bond)")
    if bond_order not in BOND_ORDERS:
        raise ValueError(f"bond_order must be one of {BOND_ORDERS}, got {bond_order!r}")
