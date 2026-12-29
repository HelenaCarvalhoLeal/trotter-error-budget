"""Thermal quench: exact vs Trotter dynamics, original vs optimized circuits.

Run from the project root:  python -m experiments.quench_dynamics

Two error sources are kept apart:

* Trotter error      |<O>_original circuit  - <O>_exact|
* Compilation error  |<O>_optimized circuit - <O>_original circuit|

The compilation error is checked against the bound 2 ||O||_op * 1e-8 implied by
unitary equivalence at tolerance 1e-8 (see `observable_error_bound`). Exits
with status 1 if any compilation error exceeds its bound.
"""

import csv
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit

from experiments.trotter_comparison import RESULTS_DIR, STEPS
from src.circuits.trotter import second_order_trotter_circuit, trotter_circuit
from src.compiler import optimize
from src.physics.density import operator_norm, trace_distance
from src.physics.observables import OBSERVABLE_NAMES, measure, observable_operators
from src.physics.quench import Quench
from src.verification.equivalence import observable_error_bound

QUENCH = Quench(J=1.0, h_initial=2.0, h_final=0.5, beta=1.0)
UNITARY_ATOL = 1e-8
ENTROPY_ATOL = 1e-12  # entropy is unitarily invariant; only rounding remains
TIME_STEP = 0.25
NUM_TIME_STEPS = 20  # t up to 5.0
CONVERGENCE_TIME = 1.0
BUILDERS: dict[str, Callable[..., QuantumCircuit]] = {
    "1st": trotter_circuit,
    "2nd": second_order_trotter_circuit,
}
COLORS = {"exact": "#191919", "1st": "#257de0", "2nd": "#f47230"}
TEXT_SECONDARY = "#666666"
ZERO_FLOOR = 1e-17  # exact zeros are drawn here on log axes


@dataclass(frozen=True)
class Row:
    """One observable of one circuit, with both error sources."""

    experiment: str
    order: str
    time: float
    steps: int
    observable: str
    exact: float
    original: float
    optimized: float
    trotter_error: float
    compilation_error: float
    compilation_bound: float
    within_bound: bool
    unitary_phase_aligned_error: float
    state_trace_distance_original_optimized: float
    state_trace_distance_original_exact: float


def evaluate(experiment: str, order: str, t: float, steps: int) -> list[Row]:
    """Optimize one Trotter circuit and compare its observables."""
    H_f = QUENCH.final_hamiltonian()
    circuit = BUILDERS[order](QUENCH.J, QUENCH.h_final, t, steps)
    result = optimize(circuit, atol=UNITARY_ATOL)
    assert result.verification is not None
    exact_state = QUENCH.exact_state(t)
    original_state = QUENCH.circuit_state(result.original)
    optimized_state = QUENCH.circuit_state(result.optimized)
    exact, original, optimized = (measure(s, H_f) for s in (exact_state, original_state, optimized_state))
    norms = {name: operator_norm(op) for name, op in observable_operators(H_f).items()}
    rows = []
    for name in OBSERVABLE_NAMES:
        compilation_error = abs(getattr(optimized, name) - getattr(original, name))
        bound = (ENTROPY_ATOL if name == "entropy"
                 else observable_error_bound(norms[name], UNITARY_ATOL))
        rows.append(Row(
            experiment=experiment,
            order=order,
            time=t,
            steps=steps,
            observable=name,
            exact=getattr(exact, name),
            original=getattr(original, name),
            optimized=getattr(optimized, name),
            trotter_error=abs(getattr(original, name) - getattr(exact, name)),
            compilation_error=compilation_error,
            compilation_bound=bound,
            within_bound=compilation_error <= bound,
            unitary_phase_aligned_error=result.verification.phase_aligned_error,
            state_trace_distance_original_optimized=trace_distance(original_state, optimized_state),
            state_trace_distance_original_exact=trace_distance(original_state, exact_state),
        ))
    return rows


def run_time_series() -> list[Row]:
    """Fixed time step: circuit k has k Trotter steps and reaches t = k * TIME_STEP."""
    return [row for order in BUILDERS for k in range(1, NUM_TIME_STEPS + 1)
            for row in evaluate("time_series", order, k * TIME_STEP, k)]


def run_convergence() -> list[Row]:
    """Fixed time, increasing steps: the circuits of the compiler benchmark."""
    return [row for order in BUILDERS for steps in STEPS
            for row in evaluate("convergence", order, CONVERGENCE_TIME, steps)]


def exact_conservation(times: np.ndarray) -> dict[str, float]:
    """Largest drift of the conserved quantities along the exact evolution."""
    H_f = QUENCH.final_hamiltonian()
    initial = QUENCH.initial_state()
    start = measure(initial, H_f)
    states = [QUENCH.exact_state(t) for t in times]
    return {
        "trace": max(abs(np.trace(s).real - 1) for s in states),
        "entropy": max(abs(measure(s, H_f).entropy - start.entropy) for s in states),
        "energy_final_hamiltonian": max(abs(measure(s, H_f).energy - start.energy) for s in states),
        "max_trace_distance_from_initial": max(trace_distance(s, initial) for s in states),
    }


def print_summary(rows: list[Row], conservation: dict[str, float]) -> None:
    print(f"Quench: J={QUENCH.J}, h {QUENCH.h_initial} -> {QUENCH.h_final}, "
          f"beta={QUENCH.beta} (T={1 / QUENCH.beta:g})")
    print("Exact evolution, max drift over t in [0, 5]:")
    for key, value in conservation.items():
        print(f"  {key:<34} {value:.2e}")
    print(f"\n{'experiment':<12} {'order':<5} {'observable':<16} {'max trotter err':>15} "
          f"{'max compile err':>15} {'bound':>9} {'ok':>3}")
    for experiment in ("time_series", "convergence"):
        for order in BUILDERS:
            for name in OBSERVABLE_NAMES:
                subset = [r for r in rows if (r.experiment, r.order, r.observable)
                          == (experiment, order, name)]
                print(f"{experiment:<12} {order:<5} {name:<16} "
                      f"{max(r.trotter_error for r in subset):>15.3e} "
                      f"{max(r.compilation_error for r in subset):>15.3e} "
                      f"{subset[0].compilation_bound:>9.1e} "
                      f"{'yes' if all(r.within_bound for r in subset) else 'NO':>3}")
    print(f"\nmax unitary phase-aligned error: {max(r.unitary_phase_aligned_error for r in rows):.2e}")
    print(f"max trace distance original vs optimized state: "
          f"{max(r.state_trace_distance_original_optimized for r in rows):.2e}")


def write_csv(rows: list[Row], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(Row)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)


def _style(axes: plt.Axes) -> None:
    axes.grid(True, alpha=0.3)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)


def plot_observables(rows: list[Row], path: Path) -> None:
    H_f = QUENCH.final_hamiltonian()
    dense = np.linspace(0, TIME_STEP * NUM_TIME_STEPS, 401)
    exact = [measure(QUENCH.exact_state(t), H_f) for t in dense]
    panels = [("magnetization_x", "Transverse magnetization m_x"),
              ("zz_correlation", "Correlation <Z1 Z2>"),
              ("energy", "Energy <H_f> (conserved exactly)")]
    figure, axes_list = plt.subplots(1, 3, figsize=(14, 4.4))
    for axes, (name, title) in zip(axes_list, panels):
        axes.plot(dense, [getattr(o, name) for o in exact], color=COLORS["exact"], linewidth=1.5,
                  label="exact")
        for order in BUILDERS:
            subset = [r for r in rows if (r.experiment, r.order, r.observable)
                      == ("time_series", order, name)]
            times = [r.time for r in subset]
            axes.plot(times, [r.original for r in subset], linestyle="none", marker="o",
                      markersize=9, markerfacecolor="white", color=COLORS[order],
                      label=f"{order} order, original")
            axes.plot(times, [r.optimized for r in subset], linestyle="none", marker="o",
                      markersize=4, color=COLORS[order], label=f"{order} order, optimized")
        axes.set_xlabel("Time t (units of 1/J)")
        axes.set_title(title)
        _style(axes)
    handles, labels = axes_list[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    figure.suptitle(f"Thermal quench h: {QUENCH.h_initial} -> {QUENCH.h_final} at T = "
                    f"{1 / QUENCH.beta:g}; Trotter dt = {TIME_STEP}. Optimized markers sit "
                    "inside the original ones.", color=TEXT_SECONDARY)
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _max_error(rows: list[Row], experiment: str, order: str, key: str, x: str) -> tuple[list, list]:
    """Max over linear observables of an error column, per x value."""
    subset = [r for r in rows if r.experiment == experiment and r.order == order
              and r.observable != "entropy"]
    xs = sorted({getattr(r, x) for r in subset})
    ys = [max(max(getattr(r, key) for r in subset if getattr(r, x) == v), ZERO_FLOOR) for v in xs]
    return xs, ys


def plot_errors(rows: list[Row], path: Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8))
    for axes, experiment, x, xlabel in ((left, "time_series", "time", "Time t"),
                                        (right, "convergence", "steps", "Trotter steps")):
        for order in BUILDERS:
            xs, trotter = _max_error(rows, experiment, order, "trotter_error", x)
            _, compilation = _max_error(rows, experiment, order, "compilation_error", x)
            axes.plot(xs, trotter, color=COLORS[order], marker="o", linewidth=2,
                      label=f"{order} order: Trotter error")
            axes.plot(xs, compilation, color=COLORS[order], marker="s", markersize=5,
                      linestyle="--", linewidth=1.5, markerfacecolor="white",
                      label=f"{order} order: compilation error")
        bound = max(r.compilation_bound for r in rows if r.observable != "entropy")
        axes.axhline(bound, color=TEXT_SECONDARY, linestyle=":", linewidth=1.5)
        axes.text(0.02, bound * 2, f"compilation bound 2||O||·1e-8 = {bound:.1e}",
                  transform=axes.get_yaxis_transform(), color=TEXT_SECONDARY)
        axes.set_yscale("log")
        axes.set_ylim(ZERO_FLOOR / 3, 3)
        axes.set_xlabel(xlabel)
        axes.set_ylabel("max |error| over m_x, m_z, <ZZ>, <H_f>")
        _style(axes)
    left.set_title(f"Fixed dt = {TIME_STEP}: error vs time")
    right.set_xscale("log", base=2)
    right.set_xticks(STEPS, [str(s) for s in STEPS])
    right.set_title(f"Fixed t = {CONVERGENCE_TIME}: error vs steps")
    right.legend(frameon=False, fontsize=8, loc="center right")
    figure.suptitle("Trotter error vs compilation error "
                    f"(values of exactly 0 drawn at {ZERO_FLOOR:g})", color=TEXT_SECONDARY)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> int:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = run_time_series() + run_convergence()
    conservation = exact_conservation(np.linspace(0, TIME_STEP * NUM_TIME_STEPS, 401))
    print_summary(rows, conservation)
    write_csv(rows, RESULTS_DIR / "quench_observables.csv")
    plot_observables(rows, RESULTS_DIR / "quench_dynamics.png")
    plot_errors(rows, RESULTS_DIR / "quench_errors.png")
    print(f"\nResults written to {RESULTS_DIR}")
    failures = [r for r in rows if not r.within_bound]
    if failures:
        print(f"COMPILATION CHANGED PHYSICS in {len(failures)} rows", file=sys.stderr)
        return 1
    print(f"All {len(rows)} compiled observables agree with the original circuits within bounds.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
