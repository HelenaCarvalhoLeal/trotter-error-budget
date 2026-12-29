"""Compare exact time evolution with first-order Trotter circuits.

Run from the project root:  python -m experiments.trotter_comparison
"""

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files; no display required

import matplotlib.pyplot as plt

from src.circuits.trotter import trotter_circuit
from src.physics.ising import exact_evolution
from src.verification.equivalence import (
    circuit_to_unitary,
    frobenius_error,
    process_fidelity,
)

J = 1.0
H_FIELD = 0.5
T = 1.0
STEPS = (1, 2, 4, 8, 16, 32, 64)
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


@dataclass(frozen=True)
class Record:
    """Cost and accuracy of one Trotter circuit."""

    steps: int
    total_gates: int
    cx_gates: int
    depth: int
    frobenius_error: float
    process_fidelity: float


def evaluate(steps: int) -> Record:
    """Build the circuit for `steps` and measure it against the exact evolution."""
    circuit = trotter_circuit(J, H_FIELD, T, steps)
    exact = exact_evolution(J, H_FIELD, T)
    approximate = circuit_to_unitary(circuit)
    return Record(
        steps=steps,
        total_gates=circuit.size(),
        cx_gates=circuit.count_ops().get("cx", 0),
        depth=circuit.depth(),
        frobenius_error=frobenius_error(exact, approximate),
        process_fidelity=process_fidelity(exact, approximate),
    )


def print_table(records: list[Record]) -> None:
    print(f"J={J}, h={H_FIELD}, t={T}")
    print(f"{'steps':>5} {'gates':>5} {'cx':>4} {'depth':>5} "
          f"{'frobenius_error':>15} {'process_fidelity':>16}")
    for r in records:
        print(f"{r.steps:>5} {r.total_gates:>5} {r.cx_gates:>4} {r.depth:>5} "
              f"{r.frobenius_error:>15.6e} {r.process_fidelity:>16.10f}")


def write_csv(records: list[Record], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(Record)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in records)


def plot_metric(
    steps: list[int],
    series: dict[str, list[float]],
    ylabel: str,
    path: Path,
    log_y: bool = False,
) -> None:
    """Save a line plot of one or more series against the number of steps."""
    figure, axes = plt.subplots(figsize=(6.4, 4.2))
    for label, values in series.items():
        axes.plot(steps, values, marker="o", label=label)
    axes.set_xscale("log", base=2)
    axes.set_xticks(steps, [str(s) for s in steps])
    if log_y:
        axes.set_yscale("log")
    axes.set_xlabel("Trotter steps")
    axes.set_ylabel(ylabel)
    axes.set_title(f"J={J}, h={H_FIELD}, t={T}")
    axes.grid(True, alpha=0.3)
    if len(series) > 1:
        axes.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_plots(records: list[Record], directory: Path) -> None:
    steps = [r.steps for r in records]
    plot_metric(
        steps,
        {"error": [r.frobenius_error for r in records]},
        "Frobenius error",
        directory / "trotter_error.png",
        log_y=True,
    )
    plot_metric(
        steps,
        {"fidelity": [r.process_fidelity for r in records]},
        "Process fidelity",
        directory / "process_fidelity.png",
    )
    plot_metric(
        steps,
        {
            "total gates": [r.total_gates for r in records],
            "CX gates": [r.cx_gates for r in records],
        },
        "Gate count",
        directory / "gate_count.png",
    )


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    records = [evaluate(steps) for steps in STEPS]
    print_table(records)
    write_csv(records, RESULTS_DIR / "trotter_comparison.csv")
    save_plots(records, RESULTS_DIR)
    print(f"\nResults written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
