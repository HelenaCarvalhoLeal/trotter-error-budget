"""Iterative, deterministic rewrite engine.

Each iteration applies every rule, in order, in a left-to-right sweep over the
circuit. A rewrite is accepted only if it strictly lowers the weighted cost;
after an accepted rewrite the same position is tried again. The engine stops at
a fixed point (an iteration with no accepted rewrite) or after
`max_iterations`. Because the cost takes finitely many values below the start
and strictly decreases, every sweep terminates.

The input circuit is never modified. By default the optimized circuit is
checked against the original with `verification.equivalence`.
"""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from qiskit import QuantumCircuit

from src.compiler.cost import CircuitCost, CostWeights, circuit_cost
from src.compiler.ir import GateSequence, from_qiskit, to_qiskit
from src.compiler.rules import DEFAULT_RULES, RewriteRule
from src.verification.equivalence import EquivalenceReport, compare_circuits


class EquivalenceError(RuntimeError):
    """Raised in strict mode when the optimized circuit is not equivalent."""


@dataclass(frozen=True)
class OptimizationResult:
    """Original and optimized circuits with costs and diagnostics."""

    original: QuantumCircuit
    optimized: QuantumCircuit
    original_cost: CircuitCost
    optimized_cost: CircuitCost
    rule_counts: Mapping[str, int]
    iterations: int
    converged: bool
    runtime_seconds: float
    verification: EquivalenceReport | None

    @property
    def cost_reduction(self) -> float:
        """Relative reduction of the weighted cost, in [0, 1]."""
        if self.original_cost.value == 0:
            return 0.0
        return 1.0 - self.optimized_cost.value / self.original_cost.value


def optimize(
    circuit: QuantumCircuit,
    rules: Sequence[RewriteRule] = DEFAULT_RULES,
    weights: CostWeights = CostWeights(),
    max_iterations: int = 100,
    verify: bool = True,
    atol: float = 1e-8,
    strict: bool = False,
) -> OptimizationResult:
    """Optimize `circuit` with rewrite rules until a fixed point.

    Args:
        circuit: Circuit to optimize; it is left unchanged.
        rules: Rules applied in this order in every iteration.
        weights: Cost weights used to accept rewrites.
        max_iterations: Maximum number of iterations (full rule sweeps).
        verify: Compare original and optimized unitaries up to global phase.
            This builds dense matrices and is meant for small circuits.
        atol: Tolerance of the equivalence check.
        strict: Raise `EquivalenceError` if verification fails.
    """
    if max_iterations < 1:
        raise ValueError(f"max_iterations must be positive, got {max_iterations}")
    original = circuit.copy()
    start = time.perf_counter()
    current = from_qiskit(original)
    counts = {rule.name: 0 for rule in rules}
    converged = False
    iterations = 0
    while iterations < max_iterations and not converged:
        iterations += 1
        changed = False
        for rule in rules:
            current, applied = _sweep(rule, current, weights)
            counts[rule.name] += applied
            changed = changed or applied > 0
        converged = not changed
    optimized = to_qiskit(current)
    runtime = time.perf_counter() - start

    report = compare_circuits(original, optimized, atol) if verify else None
    if strict and report is not None and not report.equivalent:
        raise EquivalenceError(
            f"optimized circuit differs from original: phase-aligned error "
            f"{report.phase_aligned_error:.3e} > atol {atol:.1e}"
        )
    return OptimizationResult(
        original=original,
        optimized=optimized,
        original_cost=circuit_cost(from_qiskit(original), weights),
        optimized_cost=circuit_cost(current, weights),
        rule_counts=counts,
        iterations=iterations,
        converged=converged,
        runtime_seconds=runtime,
        verification=report,
    )


def _sweep(
    rule: RewriteRule, circuit: GateSequence, weights: CostWeights
) -> tuple[GateSequence, int]:
    """Apply `rule` left to right; return the new circuit and rewrites applied."""
    applied = 0
    cost = circuit_cost(circuit, weights).value
    index = 0
    while index < len(circuit.gates):
        candidate = rule.rewrite(circuit, index)
        if candidate is not None:
            candidate_cost = circuit_cost(candidate, weights).value
            if candidate_cost < cost:
                circuit, cost = candidate, candidate_cost
                applied += 1
                continue
        index += 1
    return circuit, applied
