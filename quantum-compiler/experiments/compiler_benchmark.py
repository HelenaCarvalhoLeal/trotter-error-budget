"""Benchmark the rule-based optimizer on synthetic and Trotter circuits.

Run from the project root:  python -m experiments.compiler_benchmark

Exits with status 1 if any optimized circuit fails the equivalence check.
"""

import csv
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from qiskit import QuantumCircuit

from experiments.trotter_comparison import H_FIELD, J, RESULTS_DIR, STEPS, T
from src.circuits.synthetic import SYNTHETIC_CIRCUITS
from src.circuits.trotter import second_order_trotter_circuit, trotter_circuit
from src.compiler import optimize
from src.physics.ising import exact_evolution
from src.verification.equivalence import circuit_to_unitary, frobenius_error

FIRST_ORDER = "trotter_1st"
SECOND_ORDER = "trotter_2nd"
COLORS = {FIRST_ORDER: "#257de0", SECOND_ORDER: "#f47230"}  # categorical slots 1, 2
TEXT_SECONDARY = "#666666"


@dataclass(frozen=True)
class Row:
    """Before/after metrics of one optimized circuit."""

    group: str
    circuit: str
    steps: int | None
    gates_before: int
    gates_after: int
    cx_before: int
    cx_after: int
    depth_before: int
    depth_after: int
    cost_before: float
    cost_after: float
    cost_reduction_pct: float
    equivalent: bool
    phase_aligned_error: float
    process_fidelity: float
    exact_error_before: float | None
    exact_error_after: float | None
    rules_applied: str
    iterations: int
    converged: bool
    runtime_ms: float


def benchmark(group: str, name: str, circuit: QuantumCircuit, steps: int | None = None) -> Row:
    """Optimize one circuit; Trotter circuits are also compared to exact evolution."""
    result = optimize(circuit)
    report = result.verification
    assert report is not None
    error_before = error_after = None
    if steps is not None:
        exact = exact_evolution(J, H_FIELD, T)
        error_before = frobenius_error(exact, circuit_to_unitary(result.original))
        error_after = frobenius_error(exact, circuit_to_unitary(result.optimized))
    before, after = result.original_cost, result.optimized_cost
    return Row(
        group=group,
        circuit=name,
        steps=steps,
        gates_before=before.gates,
        gates_after=after.gates,
        cx_before=before.two_qubit_gates,
        cx_after=after.two_qubit_gates,
        depth_before=before.depth,
        depth_after=after.depth,
        cost_before=before.value,
        cost_after=after.value,
        cost_reduction_pct=100 * result.cost_reduction,
        equivalent=report.equivalent,
        phase_aligned_error=report.phase_aligned_error,
        process_fidelity=report.process_fidelity,
        exact_error_before=error_before,
        exact_error_after=error_after,
        rules_applied=";".join(f"{k}={v}" for k, v in result.rule_counts.items() if v),
        iterations=result.iterations,
        converged=result.converged,
        runtime_ms=1000 * result.runtime_seconds,
    )


def run_all() -> list[Row]:
    rows = [benchmark("synthetic", name, build()) for name, build in SYNTHETIC_CIRCUITS.items()]
    builders: dict[str, Callable[..., QuantumCircuit]] = {
        FIRST_ORDER: trotter_circuit,
        SECOND_ORDER: second_order_trotter_circuit,
    }
    for group, builder in builders.items():
        for steps in STEPS:
            rows.append(benchmark(group, f"{group}_n{steps}", builder(J, H_FIELD, T, steps), steps))
    return rows


def print_table(rows: list[Row]) -> None:
    print(f"Trotter parameters: J={J}, h={H_FIELD}, t={T}; cost = gates + 9*CX + depth")
    header = (f"{'circuit':<24} {'gates':>9} {'cx':>9} {'depth':>9} {'cost':>11} "
              f"{'red.%':>6} {'equiv':>5} {'err_vs_exact':>12} {'ms':>6}  rules")
    print(header)
    print("-" * len(header))
    for r in rows:
        exact = f"{r.exact_error_after:.3e}" if r.exact_error_after is not None else "-"
        print(f"{r.circuit:<24} {r.gates_before:>4}->{r.gates_after:<4} "
              f"{r.cx_before:>4}->{r.cx_after:<4} {r.depth_before:>4}->{r.depth_after:<4} "
              f"{r.cost_before:>5.0f}->{r.cost_after:<5.0f} {r.cost_reduction_pct:>6.1f} "
              f"{'yes' if r.equivalent else 'NO':>5} {exact:>12} {r.runtime_ms:>6.1f}  "
              f"{r.rules_applied or '-'}")


def write_csv(rows: list[Row], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(Row)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)


def _style(axes: plt.Axes) -> None:
    axes.grid(True, alpha=0.3)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)


def plot_trotter_costs(rows: list[Row], path: Path) -> None:
    """Gates, CX and depth before/after, against Trotter steps."""
    metrics = [("gates", "Total gates"), ("cx", "CX gates"), ("depth", "Depth")]
    figure, panels = plt.subplots(1, 3, figsize=(13, 4.2))
    for axes, (metric, title) in zip(panels, metrics):
        for group, label in ((FIRST_ORDER, "1st order"), (SECOND_ORDER, "2nd order")):
            subset = [r for r in rows if r.group == group]
            steps = [r.steps for r in subset]
            axes.plot(steps, [getattr(r, f"{metric}_before") for r in subset], color=COLORS[group],
                      linestyle="--", marker="o", markerfacecolor="white", linewidth=2,
                      markersize=8, label=f"{label}, original")
            axes.plot(steps, [getattr(r, f"{metric}_after") for r in subset], color=COLORS[group],
                      marker="o", linewidth=2, markersize=5, label=f"{label}, optimized")
        axes.set_xscale("log", base=2)
        axes.set_yscale("log")
        axes.set_xticks(STEPS, [str(s) for s in STEPS])
        axes.set_xlabel("Trotter steps")
        axes.set_title(title)
        _style(axes)
    panels[0].legend(frameon=False)
    figure.suptitle(f"Circuit cost before and after optimization (J={J}, h={H_FIELD}, t={T}). "
                    "1st-order lines overlap: no reduction.", color=TEXT_SECONDARY)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_error_vs_cost(rows: list[Row], path: Path) -> None:
    """Accuracy against circuit size: the precision/cost trade-off."""
    figure, axes = plt.subplots(figsize=(7, 4.6))
    series = [
        (FIRST_ORDER, "after", "-", "o", "1st order (optimizer: no change)"),
        (SECOND_ORDER, "before", "--", "o", "2nd order, original"),
        (SECOND_ORDER, "after", "-", "s", "2nd order, optimized"),
    ]
    for group, stage, style, marker, label in series:
        subset = [r for r in rows if r.group == group]
        axes.plot([getattr(r, f"gates_{stage}") for r in subset],
                  [r.exact_error_after for r in subset], color=COLORS[group], linestyle=style,
                  marker=marker, markerfacecolor="white" if stage == "before" else None,
                  linewidth=2, markersize=7, label=label)
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlabel("Total gates")
    axes.set_ylabel("Frobenius error vs exact evolution")
    axes.set_title(f"Accuracy vs circuit size (J={J}, h={H_FIELD}, t={T})")
    axes.legend(frameon=False)
    _style(axes)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_synthetic(rows: list[Row], path: Path) -> None:
    """Gate count before/after for each synthetic circuit."""
    subset = [r for r in rows if r.group == "synthetic"]
    names = [r.circuit for r in subset]
    positions = range(len(subset))
    height = 0.38
    figure, axes = plt.subplots(figsize=(8, 4.8))
    axes.barh([p - height / 2 for p in positions], [r.gates_before for r in subset], height,
              color="#84b9f3", edgecolor="white", linewidth=2, label="original")
    axes.barh([p + height / 2 for p in positions], [r.gates_after for r in subset], height,
              color="#1b64be", edgecolor="white", linewidth=2, label="optimized")
    for p, r in zip(positions, subset):
        axes.text(max(r.gates_before, r.gates_after) + 1, p,
                  f"{r.gates_before} → {r.gates_after}", va="center", color=TEXT_SECONDARY)
    axes.set_yticks(list(positions), names)
    axes.invert_yaxis()
    axes.set_xlabel("Total gates")
    axes.set_title("Synthetic circuits: gates before and after optimization")
    axes.set_xlim(0, 1.2 * max(r.gates_before for r in subset))
    axes.legend(frameon=False, loc="upper right")
    axes.grid(True, axis="x", alpha=0.3)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> int:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = run_all()
    print_table(rows)
    write_csv(rows, RESULTS_DIR / "compiler_benchmark.csv")
    plot_trotter_costs(rows, RESULTS_DIR / "compiler_trotter_costs.png")
    plot_error_vs_cost(rows, RESULTS_DIR / "compiler_error_vs_gates.png")
    plot_synthetic(rows, RESULTS_DIR / "compiler_synthetic.png")
    failures = [r.circuit for r in rows if not r.equivalent]
    print(f"\nResults written to {RESULTS_DIR}")
    if failures:
        print(f"EQUIVALENCE FAILURES: {', '.join(failures)}", file=sys.stderr)
        return 1
    print(f"All {len(rows)} optimized circuits are equivalent to their originals (atol=1e-8).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
