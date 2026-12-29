"""Compare the rule-based compiler with Qiskit and tket on Ising Trotter circuits.

Run from the project root:  python -m experiments.baseline_comparison

Every tool receives the same circuit over the gate set {CX, RX, RZ} and must
return a circuit over that set, with default settings and no tuning:

* ours         `src.compiler.optimize` (4 rules, greedy, default cost)
* qiskit_O0..3 `qiskit.transpile(basis_gates=[cx, rx, rz], optimization_level=k, seed_transpiler=0)`
* tket_light   RemoveRedundancies, CommuteThroughMultis, RemoveRedundancies
* tket_full    FullPeepholeOptimise

followed by tket's AutoRebase to {CX, Rx, Rz}. All outputs are measured with the
same functions (gates, CX, depth, weighted cost of `src.compiler.cost`) and
checked against the input by random-state agreement (all N) and by dense
unitaries (N <= DENSE_MAX_SPINS). The qiskit transpiler is used here only as a
baseline, never inside our compiler.

Exits with status 1 if any tool returns a circuit that is not equivalent. Rows where a tool makes the
weighted cost *worse* (tket can add depth) are reported, not treated as failures.
"""

import csv
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from pytket import OpType
from pytket.extensions.qiskit import qiskit_to_tk, tk_to_qiskit
from pytket.passes import (
    AutoRebase,
    BasePass,
    CommuteThroughMultis,
    FullPeepholeOptimise,
    RemoveRedundancies,
    SequencePass,
)
from qiskit import QuantumCircuit, transpile

from experiments.trotter_comparison import RESULTS_DIR
from src.circuits.chain import chain_trotter_circuit
from src.compiler import optimize
from src.compiler.cost import circuit_cost
from src.compiler.ir import from_qiskit
from src.verification.equivalence import are_equivalent, circuit_to_unitary, phase_aligned_error
from src.verification.statevector import random_state_agreement

J = 1.0
H_FIELD = 0.5
TIME = 1.0
SIZES = (2, 4, 6, 12)
STEPS = (1, 2, 4, 8, 16, 32)
DENSE_MAX_SPINS = 6
AGREEMENT_TOL = 1e-8
BASIS = ["cx", "rx", "rz"]
TOOLS = ("ours", "qiskit_O0", "qiskit_O1", "qiskit_O2", "qiskit_O3", "tket_light", "tket_full")
COLORS = {"ours": "#191919", "qiskit_O1": "#257de0", "qiskit_O3": "#8fbbef",
          "tket_light": "#f47230", "tket_full": "#c24a10", "qiskit_O0": "#aaaaaa", "qiskit_O2": "#5a9be8"}
TEXT_SECONDARY = "#666666"


def run_ours(circuit: QuantumCircuit) -> QuantumCircuit:
    return optimize(circuit, verify=False).optimized


def run_qiskit(level: int) -> Callable[[QuantumCircuit], QuantumCircuit]:
    return lambda circuit: transpile(circuit, basis_gates=BASIS, optimization_level=level, seed_transpiler=0)


def run_tket(compiler_pass: Callable[[], BasePass]) -> Callable[[QuantumCircuit], QuantumCircuit]:
    def apply(circuit: QuantumCircuit) -> QuantumCircuit:
        tk = qiskit_to_tk(circuit)
        compiler_pass().apply(tk)
        AutoRebase({OpType.CX, OpType.Rx, OpType.Rz}).apply(tk)
        return tk_to_qiskit(tk)
    return apply


RUNNERS: dict[str, Callable[[QuantumCircuit], QuantumCircuit]] = {
    "ours": run_ours,
    **{f"qiskit_O{k}": run_qiskit(k) for k in range(4)},
    "tket_light": run_tket(lambda: SequencePass([RemoveRedundancies(), CommuteThroughMultis(),
                                                 RemoveRedundancies()])),
    "tket_full": run_tket(FullPeepholeOptimise),
}


@dataclass(frozen=True)
class Row:
    tool: str
    num_spins: int
    periodic: bool
    order: int
    steps: int
    gates_before: int
    gates_after: int
    cx_before: int
    cx_after: int
    depth_before: int
    depth_after: int
    cost_before: float
    cost_after: float
    cost_reduction_pct: float
    random_state_error: float
    dense_phase_aligned_error: float | None
    runtime_ms: float


def evaluate(tool: str, circuit: QuantumCircuit, n_spins: int, periodic: bool, order: int, steps: int) -> Row:
    start = time.perf_counter()
    output = RUNNERS[tool](circuit)
    runtime = 1000 * (time.perf_counter() - start)
    before, after = circuit_cost(from_qiskit(circuit)), circuit_cost(from_qiskit(output))
    dense = (phase_aligned_error(circuit_to_unitary(circuit), circuit_to_unitary(output))
             if n_spins <= DENSE_MAX_SPINS else None)
    return Row(tool=tool, num_spins=n_spins, periodic=periodic, order=order, steps=steps,
               gates_before=before.gates, gates_after=after.gates,
               cx_before=before.two_qubit_gates, cx_after=after.two_qubit_gates,
               depth_before=before.depth, depth_after=after.depth,
               cost_before=before.value, cost_after=after.value,
               cost_reduction_pct=100 * (1 - after.value / before.value),
               random_state_error=random_state_agreement(circuit, output),
               dense_phase_aligned_error=dense, runtime_ms=runtime)


def run() -> list[Row]:
    rows = []
    for n_spins in SIZES:
        for periodic in (False, True):
            if periodic and n_spins < 3:
                continue
            for order in (1, 2):
                for steps in STEPS:
                    circuit = chain_trotter_circuit(n_spins, J, H_FIELD, TIME, steps, order, periodic)
                    rows.extend(evaluate(tool, circuit, n_spins, periodic, order, steps) for tool in TOOLS)
    return rows


def failures(rows: list[Row]) -> list[str]:
    problems = [f"not equivalent (random states): {r}" for r in rows if r.random_state_error > AGREEMENT_TOL]
    problems += [f"not equivalent (dense): {r}" for r in rows
                 if r.dense_phase_aligned_error is not None and r.dense_phase_aligned_error > 1e-8]
    return problems


def key(r: Row) -> tuple:
    return (r.num_spins, r.periodic, r.order, r.steps)


def print_summary(rows: list[Row]) -> None:
    print(f"qiskit {version('qiskit')}, pytket {version('pytket')}, J={J}, h={H_FIELD}, t={TIME}")
    print(f"rows: {len(rows)}; max random-state error {max(r.random_state_error for r in rows):.2e}; "
          f"max dense error {max(r.dense_phase_aligned_error or 0 for r in rows):.2e}")
    by_key: dict[tuple, dict[str, Row]] = {}
    for r in rows:
        by_key.setdefault(key(r), {})[r.tool] = r
    print("\nmean cost reduction % over all circuits, by order:")
    for order in (1, 2):
        print(f"  order {order}: " + "  ".join(
            f"{tool} {np.mean([r.cost_reduction_pct for r in rows if r.tool == tool and r.order == order]):.2f}"
            for tool in TOOLS))
    print("\nrows where the tool raised the weighted cost:")
    print("  " + "  ".join(f"{tool} {sum(r.cost_after > r.cost_before for r in rows if r.tool == tool)}"
                           for tool in TOOLS))
    for label, keep in (("N = 2 (a single 2-qubit block)", lambda k: k[0] == 2),
                        ("N >= 3", lambda k: k[0] >= 3)):
        print(f"\nours vs each baseline, {label}: gates / CX / depth as fewer-equal-more (negative = ours better)")
        groups = [g for k, g in by_key.items() if keep(k)]
        print(f"  circuits: {len(groups)}")
        for tool in TOOLS[1:]:
            counts = []
            for metric in ("gates_after", "cx_after", "depth_after"):
                diffs = [getattr(g["ours"], metric) - getattr(g[tool], metric) for g in groups]
                counts.append(f"{sum(d < 0 for d in diffs)}/{sum(d == 0 for d in diffs)}/{sum(d > 0 for d in diffs)}")
            print(f"  vs {tool:<11} gates {counts[0]:<10} CX {counts[1]:<10} depth {counts[2]}")
    print("\nmedian runtime (ms) by tool, N = 12:")
    print("  " + "  ".join(f"{tool} {np.median([r.runtime_ms for r in rows if r.tool == tool and r.num_spins == 12]):.0f}"
                           for tool in TOOLS))
    print("\nexample N = 2, open, n = 32, order 1 (resynthesis case):")
    for tool in TOOLS:
        r = by_key[(2, False, 1, 32)][tool]
        print(f"  {tool:<11} gates {r.gates_before}->{r.gates_after}  CX {r.cx_after}  depth {r.depth_after}")
    print("\nexample N = 12, open, n = 32, order 2:")
    for tool in TOOLS:
        r = by_key[(12, False, 2, 32)][tool]
        print(f"  {tool:<11} gates {r.gates_before}->{r.gates_after}  CX {r.cx_after}  "
              f"depth {r.depth_before}->{r.depth_after}  cost -{r.cost_reduction_pct:.2f}%")


def write_csv(rows: list[Row], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(Row)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)


def plot(rows: list[Row], path: Path) -> None:
    figure, axes_list = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for axes, order in zip(axes_list, (1, 2)):
        for tool in TOOLS:
            sub = [r for r in rows if (r.tool, r.order, r.steps, r.periodic) == (tool, order, 32, False)]
            axes.plot([r.num_spins for r in sub], [r.cost_reduction_pct for r in sub], marker="o",
                      color=COLORS[tool], label=tool, linewidth=2 if tool == "ours" else 1.2)
        axes.set_xlabel("Spins N")
        axes.set_title(f"{'1st' if order == 1 else '2nd'} order, open chain, n = 32")
        axes.grid(True, alpha=0.3)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
    axes_list[0].set_ylabel("Cost reduction (%)")
    axes_list[1].legend(frameon=False, fontsize=8)
    figure.suptitle("Gate-set {CX, RX, RZ}; overlapping lines mean identical results", color=TEXT_SECONDARY)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> int:
    rows = run()
    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(rows, RESULTS_DIR / "baseline_comparison.csv")
    plot(rows, RESULTS_DIR / "baseline_comparison.png")
    print_summary(rows)
    problems = failures(rows)
    print(f"\nfailures: {len(problems)}")
    for problem in problems[:10]:
        print("  ", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
