"""Equilibrium thermodynamics of the two-spin Ising model.

Run from the project root:  python -m experiments.thermodynamics
"""

import csv
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from experiments.trotter_comparison import RESULTS_DIR
from src.physics.ising import hamiltonian
from src.physics.observables import measure
from src.physics.thermodynamics import heat_capacity, log_partition_function, thermal_state

J = 1.0
FIELD_RATIOS = (0.25, 0.5, 1.0, 2.0)
TEMPERATURES = np.logspace(-2, 2, 81)
# Sequential blue ramp: an ordered parameter gets one hue, light -> dark.
RATIO_COLORS = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
TEXT_SECONDARY = "#666666"


@dataclass(frozen=True)
class Row:
    """Equilibrium quantities at one (h/J, T)."""

    h_over_J: float
    temperature: float
    beta: float
    log_partition_function: float
    free_energy: float
    energy: float
    entropy: float
    heat_capacity: float
    magnetization_x: float
    magnetization_z: float
    zz_correlation: float


def evaluate(ratio: float, temperature: float) -> Row:
    H = hamiltonian(J, ratio * J)
    beta = 1.0 / temperature
    log_z = log_partition_function(H, beta)
    observables = measure(thermal_state(H, beta), H)
    return Row(
        h_over_J=ratio,
        temperature=float(temperature),
        beta=beta,
        log_partition_function=log_z,
        free_energy=-temperature * log_z,
        energy=observables.energy,
        entropy=observables.entropy,
        heat_capacity=heat_capacity(H, beta),
        magnetization_x=observables.magnetization_x,
        magnetization_z=observables.magnetization_z,
        zz_correlation=observables.zz_correlation,
    )


def print_summary(rows: list[Row]) -> None:
    print(f"J={J}; T from {TEMPERATURES[0]:g} to {TEMPERATURES[-1]:g} ({len(TEMPERATURES)} points)")
    print(f"{'h/J':>5} {'T':>7} {'U':>9} {'S':>8} {'C':>8} {'m_x':>8} {'m_z':>9} {'<ZZ>':>8}")
    for r in rows:
        if any(math.isclose(r.temperature, T) for T in (0.01, 1.0, 100.0)):
            print(f"{r.h_over_J:>5} {r.temperature:>7.2f} {r.energy:>9.5f} {r.entropy:>8.5f} "
                  f"{r.heat_capacity:>8.5f} {r.magnetization_x:>8.5f} {r.magnetization_z:>9.1e} "
                  f"{r.zz_correlation:>8.5f}")
    print(f"Reference: ln 2 = {math.log(2):.5f}, ln 4 = {math.log(4):.5f}; "
          f"ground energy -sqrt(J^2 + 4h^2)")
    print(f"max |m_z| over all rows: {max(abs(r.magnetization_z) for r in rows):.1e}")


def write_csv(rows: list[Row], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(Row)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)


def plot(rows: list[Row], path: Path) -> None:
    panels = [
        ("energy", "Mean energy U"),
        ("entropy", "Von Neumann entropy S"),
        ("heat_capacity", "Heat capacity C"),
        ("magnetization_x", "Transverse magnetization m_x"),
        ("zz_correlation", "Correlation <Z1 Z2>"),
    ]
    figure, axes_grid = plt.subplots(2, 3, figsize=(13, 7.4))
    axes_list = axes_grid.ravel()
    for axes, (key, title) in zip(axes_list, panels):
        for ratio, color in zip(FIELD_RATIOS, RATIO_COLORS):
            subset = [r for r in rows if r.h_over_J == ratio]
            axes.plot([r.temperature for r in subset], [getattr(r, key) for r in subset],
                      color=color, linewidth=2, label=f"h/J = {ratio:g}")
        axes.set_xscale("log")
        axes.set_xlabel("Temperature T (units of J)")
        axes.set_title(title)
        axes.grid(True, alpha=0.3)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
    entropy_axes = axes_list[1]
    for value, label in ((math.log(4), "ln 4"), (math.log(2), "ln 2")):
        entropy_axes.axhline(value, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
        entropy_axes.text(0.011, value + 0.03, label, color=TEXT_SECONDARY)
    axes_list[0].legend(frameon=False)
    legend_axes = axes_list[5]
    legend_axes.axis("off")
    legend_axes.text(0.0, 0.95,
                     "H = -J Z1Z2 - h (X1 + X2),  J = 1\n\n"
                     "m_z = <(Z1 + Z2)/2> = 0 at every T:\n"
                     "the spin flip X1X2 commutes with H.\n\n"
                     "High T: S -> ln 4, U -> 0, C -> 0.\n"
                     "Low T: S -> 0 (non-degenerate ground state),\n"
                     "U -> -sqrt(J^2 + 4h^2).",
                     va="top", color=TEXT_SECONDARY)
    figure.suptitle("Canonical ensemble of the two-spin transverse-field Ising model")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = [evaluate(ratio, T) for ratio in FIELD_RATIOS for T in TEMPERATURES]
    print_summary(rows)
    write_csv(rows, RESULTS_DIR / "thermodynamics.csv")
    plot(rows, RESULTS_DIR / "thermodynamics.png")
    print(f"\nResults written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
