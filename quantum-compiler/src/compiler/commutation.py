"""Sufficient condition for two gates to commute.

Each supported gate is diagonal in a product basis chosen qubit by qubit:

* Z basis: Z, RZ and the control of CX;
* X basis: X, RX and the target of CX (CX = I x |+><+| + Z x |-><-|);
* Y basis: Y, RY.

H has no such basis. If, on every qubit two gates share, they are diagonal in
the same basis, each can be written as sum_k P_k (x) A_k, where P_k projects
onto a common basis state of the shared qubits and A_k acts only on that gate's
remaining qubits. The A_k of one gate and the B_k of the other act on disjoint
qubits, so the gates commute. The condition is sufficient, not necessary: it may
miss some commuting pairs but never declares a non-commuting pair commuting.
"""

from src.compiler.ir import Gate

_SINGLE_QUBIT_BASIS = {
    "x": "X", "rx": "X",
    "y": "Y", "ry": "Y",
    "z": "Z", "rz": "Z",
}


def basis_on(gate: Gate, qubit: int) -> str | None:
    """Return the basis in which `gate` is diagonal on `qubit`, if any."""
    if gate.name == "cx":
        return "Z" if qubit == gate.qubits[0] else "X"
    return _SINGLE_QUBIT_BASIS.get(gate.name)


def commute(first: Gate, second: Gate) -> bool:
    """Return True if the two gates are known to commute."""
    if "id" in (first.name, second.name):
        return True
    for qubit in set(first.qubits) & set(second.qubits):
        basis = basis_on(first, qubit)
        if basis is None or basis != basis_on(second, qubit):
            return False
    return True
