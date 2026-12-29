"""Minimal gate-list representation used by the optimizer.

Rewrite rules operate on an immutable sequence of gates rather than on Qiskit
objects. Conversion to and from `QuantumCircuit` is lossless for the supported
gate set, including the circuit's global phase, which rules may change (for
example, RX(2*pi) = -I is removed by adding pi to the global phase).
"""

from dataclasses import dataclass

from qiskit import QuantumCircuit

SELF_INVERSE_GATES = frozenset({"x", "y", "z", "h", "cx"})
ROTATION_GATES = frozenset({"rx", "ry", "rz"})
IDENTITY_GATES = frozenset({"id"})
SUPPORTED_GATES = SELF_INVERSE_GATES | ROTATION_GATES | IDENTITY_GATES
TWO_QUBIT_GATES = frozenset({"cx"})


class UnsupportedGateError(ValueError):
    """Raised when a circuit contains an operation the optimizer cannot model."""


@dataclass(frozen=True)
class Gate:
    """One gate: name, ordered qubit indices (control first) and parameters."""

    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()

    @property
    def angle(self) -> float:
        """Rotation angle of an RX/RY/RZ gate."""
        return self.params[0]


@dataclass(frozen=True)
class GateSequence:
    """An immutable circuit: gates in application order plus a global phase."""

    num_qubits: int
    gates: tuple[Gate, ...]
    global_phase: float = 0.0

    def with_gates(self, gates: list[Gate], phase_shift: float = 0.0) -> "GateSequence":
        """Return a copy with new gates and the global phase shifted."""
        return GateSequence(self.num_qubits, tuple(gates), self.global_phase + phase_shift)


def from_qiskit(circuit: QuantumCircuit) -> GateSequence:
    """Convert a bound, measurement-free circuit of supported gates."""
    gates = []
    for instruction in circuit.data:
        operation = instruction.operation
        if operation.name not in SUPPORTED_GATES:
            raise UnsupportedGateError(
                f"unsupported operation {operation.name!r}; "
                f"supported: {sorted(SUPPORTED_GATES)}"
            )
        qubits = tuple(circuit.find_bit(q).index for q in instruction.qubits)
        params = tuple(_to_float(p, operation.name) for p in operation.params)
        gates.append(Gate(operation.name, qubits, params))
    phase = _to_float(circuit.global_phase, "global_phase")
    return GateSequence(circuit.num_qubits, tuple(gates), phase)


def to_qiskit(sequence: GateSequence) -> QuantumCircuit:
    """Convert back to a new `QuantumCircuit`."""
    circuit = QuantumCircuit(sequence.num_qubits, global_phase=sequence.global_phase)
    for gate in sequence.gates:
        getattr(circuit, gate.name)(*gate.params, *gate.qubits)
    return circuit


def _to_float(value: object, owner: str) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except TypeError as error:
        raise UnsupportedGateError(f"{owner} has an unbound parameter: {value}") from error
