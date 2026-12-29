"""Circuit cost model."""

from dataclasses import dataclass

from src.compiler.ir import TWO_QUBIT_GATES, GateSequence


@dataclass(frozen=True)
class CostWeights:
    """Weights of the linear cost value = gates + two_qubit * CX + depth * depth.

    The default makes a two-qubit gate ten times as expensive as a single-qubit
    gate (it is counted in both terms), a hardware-agnostic convention that
    reflects their typically much higher error rates.
    """

    gates: float = 1.0
    two_qubit_gates: float = 9.0
    depth: float = 1.0


@dataclass(frozen=True)
class CircuitCost:
    """Cost metrics of one circuit."""

    gates: int
    two_qubit_gates: int
    depth: int
    value: float


def circuit_depth(sequence: GateSequence) -> int:
    """Return the length of the longest chain of gates sharing qubits."""
    levels = [0] * sequence.num_qubits
    for gate in sequence.gates:
        level = max(levels[q] for q in gate.qubits) + 1
        for qubit in gate.qubits:
            levels[qubit] = level
    return max(levels, default=0)


def circuit_cost(sequence: GateSequence, weights: CostWeights = CostWeights()) -> CircuitCost:
    """Return gate count, two-qubit gate count, depth and weighted value."""
    gates = len(sequence.gates)
    two_qubit = sum(gate.name in TWO_QUBIT_GATES for gate in sequence.gates)
    depth = circuit_depth(sequence)
    value = weights.gates * gates + weights.two_qubit_gates * two_qubit + weights.depth * depth
    return CircuitCost(gates, two_qubit, depth, value)
