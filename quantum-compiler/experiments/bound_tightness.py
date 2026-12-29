"""How tight is the observable error bound?

Run from the project root:  python -m experiments.bound_tightness

For a Trotter circuit V approximating U = exp(-iHt) and an observable O,

    |<O>_V - <O>_U|  <=  2 ||O|| ||U - V||_op           (Holder, any state)
                    ... <=  2 ||O|| eps_analytic          (commutator bound)

The bound is a product of two inequalities, so its looseness splits in two:

* Holder looseness:      measured / (2 ||O|| eps_op)
    - for one state (thermal quench state, random pure states);
    - for the worst state, where the supremum over states is exactly
      ||V^dag O V - U^dag O U||_op (so only Holder's slack remains);
* commutator looseness:  eps_op / eps_analytic, with eps_op = ||U - V||_op
  after aligning the global phase.

Analytic bounds (A = -J Z1Z2, F = -h (X1 + X2), time t, n steps):

* first order  [Childs et al. 2021]:   t^2 ||[A, F]|| / (2 n)
* second order (Strang, F outer):       t^3 / n^2 (||[A,[A,F]]|| / 12 + ||[F,[F,A]]|| / 24)

Exits with status 1 if any bound is violated (above rounding).
"""

import csv
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit

from experiments.trotter_comparison import RESULTS_DIR, STEPS
from src.circuits.trotter import second_order_trotter_circuit, trotter_circuit
from src.physics.density import expectation, operator_norm
from src.physics.ising import PAULI_X, PAULI_Z, IDENTITY, exact_evolution, hamiltonian
from src.physics.ising import transverse_magnetization, zz_correlation
from src.physics.thermodynamics import thermal_state
from src.verification.equivalence import circuit_to_unitary, observable_error_bound

J = 1.0
H_INITIAL = 2.0  # pre-quench field of the thermal state
H_FINAL_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
TIMES = (0.5, 1.0, 2.0, 4.0)
BETA = 1.0
NUM_RANDOM_STATES = 200
SEED = 20260101
RELATIVE_SLACK = 1e-9  # rounding allowance on "measured <= bound"
BOUND_FLOOR = 1e-12  # below this the ratio only measures rounding
ORDERS = {"1st": trotter_circuit, "2nd": second_order_trotter_circuit}
COLORS = {"1st": "#257de0", "2nd": "#f47230"}
TEXT_SECONDARY = "#666666"


@dataclass(frozen=True)
class Row:
    order: str
    time: float
    steps: int
    h: float
    observable: str
    operator_norm: float
    eps_operator: float
    eps_frobenius: float
    eps_analytic: float
    bound_operator: float  # 2 ||O|| eps_op
    bound_frobenius: float  # library bound, 2 ||O|| eps_F
    bound_analytic: float  # 2 ||O|| eps_analytic
    measured_thermal: float
    measured_random_median: float
    measured_random_max: float
    worst_state: float  # sup over states of the observable error


def commutator(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return x @ y - y @ x


def analytic_epsilon(order: str, h: float, t: float, steps: int) -> float:
    zz = -J * np.kron(PAULI_Z, PAULI_Z)
    field = -h * (np.kron(PAULI_X, IDENTITY) + np.kron(IDENTITY, PAULI_X))
    if order == "1st":
        return t**2 * operator_norm(commutator(zz, field)) / (2 * steps)
    return t**3 / steps**2 * (operator_norm(commutator(zz, commutator(zz, field))) / 12
                              + operator_norm(commutator(field, commutator(field, zz))) / 24)


def phase_aligned(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    overlap = np.vdot(candidate, reference)
    phase = overlap / abs(overlap) if abs(overlap) > 0 else 1.0
    return phase * candidate


def random_pure_states(rng: np.random.Generator, count: int) -> list[np.ndarray]:
    """Haar-random pure states of two qubits, as density matrices."""
    vectors = rng.normal(size=(count, 4)) + 1j * rng.normal(size=(count, 4))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return [np.outer(v, v.conj()) for v in vectors]


def observables(h: float) -> dict[str, np.ndarray]:
    return {"energy": hamiltonian(J, h), "magnetization_x": transverse_magnetization(),
            "zz_correlation": zz_correlation()}


def evaluate(order: str, t: float, steps: int, h: float, states: list[np.ndarray],
             thermal: np.ndarray) -> list[Row]:
    exact = exact_evolution(J, h, t)
    circuit: QuantumCircuit = ORDERS[order](J, h, t, steps)
    approx = phase_aligned(exact, circuit_to_unitary(circuit, big_endian=True))
    eps_operator = operator_norm(exact - approx)
    eps_frobenius = float(np.linalg.norm(exact - approx))
    eps_analytic = analytic_epsilon(order, h, t, steps)
    rows = []
    for name, op in observables(h).items():
        norm = operator_norm(op)

        def error(rho: np.ndarray) -> float:
            return abs(expectation(approx @ rho @ approx.conj().T, op)
                       - expectation(exact @ rho @ exact.conj().T, op))

        random_errors = [error(rho) for rho in states]
        heisenberg = approx.conj().T @ op @ approx - exact.conj().T @ op @ exact
        rows.append(Row(
            order=order, time=t, steps=steps, h=h, observable=name, operator_norm=norm,
            eps_operator=eps_operator, eps_frobenius=eps_frobenius, eps_analytic=eps_analytic,
            bound_operator=observable_error_bound(norm, eps_operator),
            bound_frobenius=observable_error_bound(norm, eps_frobenius),
            bound_analytic=observable_error_bound(norm, eps_analytic),
            measured_thermal=error(thermal),
            measured_random_median=float(np.median(random_errors)),
            measured_random_max=max(random_errors),
            worst_state=operator_norm(heisenberg),
        ))
    return rows


def run() -> list[Row]:
    rng = np.random.default_rng(SEED)
    states = random_pure_states(rng, NUM_RANDOM_STATES)
    thermal = thermal_state(hamiltonian(J, H_INITIAL), BETA)
    return [row for order in ORDERS for h in H_FINAL_GRID for t in TIMES for steps in STEPS
            for row in evaluate(order, t, steps, h, states, thermal)]


def violations(rows: list[Row]) -> list[str]:
    """Every chain of inequalities must hold: measured <= worst <= 2||O|| eps_op <= analytic."""
    problems = []
    for r in rows:
        chain = [("measured_thermal", r.measured_thermal), ("measured_random_max", r.measured_random_max),
                 ("worst_state", r.worst_state)]
        for label, value in chain:
            if value > r.bound_operator * (1 + RELATIVE_SLACK) + 1e-14:
                problems.append(f"{label} > 2||O||eps_op: {r}")
        if r.bound_operator > r.bound_analytic * (1 + RELATIVE_SLACK) + 1e-14:
            problems.append(f"2||O||eps_op > analytic bound: {r}")
        if r.eps_operator > r.eps_frobenius * (1 + RELATIVE_SLACK) + 1e-14:
            problems.append(f"eps_op > eps_F: {r}")
    return problems


def ratios(rows: list[Row], numerator, denominator) -> np.ndarray:
    values = [numerator(r) / denominator(r) for r in rows if denominator(r) > BOUND_FLOOR]
    return np.array(values)


def describe(values: np.ndarray) -> str:
    if len(values) == 0:
        return "n/a"
    return (f"min {values.min():.3f}  median {np.median(values):.3f}  "
            f"p90 {np.quantile(values, 0.9):.3f}  max {values.max():.3f}  (N={len(values)})")


def print_summary(rows: list[Row]) -> None:
    quantities = {
        "Holder, thermal state   (measured / 2||O||eps_op)":
            lambda r: r.measured_thermal / r.bound_operator,
        "Holder, random pure max (measured / 2||O||eps_op)":
            lambda r: r.measured_random_max / r.bound_operator,
        "Holder, worst state     (sup / 2||O||eps_op)":
            lambda r: r.worst_state / r.bound_operator,
        "commutator              (eps_op / eps_analytic)":
            lambda r: r.eps_operator / r.eps_analytic,
        "total, thermal state    (measured / analytic bound)":
            lambda r: r.measured_thermal / r.bound_analytic,
        "total, worst state      (sup / analytic bound)":
            lambda r: r.worst_state / r.bound_analytic,
        "library Frobenius bound (eps_op / eps_F)":
            lambda r: r.eps_operator / r.eps_frobenius,
    }
    denominators = {"commutator": lambda r: r.eps_analytic,
                    "library": lambda r: r.eps_frobenius}
    for order in ORDERS:
        print(f"\n=== {order} order ({sum(1 for r in rows if r.order == order)} rows) ===")
        for observable in ("energy", "magnetization_x", "zz_correlation"):
            subset = [r for r in rows if r.order == order and r.observable == observable]
            print(f"-- {observable}")
            for label, fn in quantities.items():
                key = ("commutator" if label.startswith("commutator")
                       else "library" if label.startswith("library") else None)
                floor = denominators.get(key, lambda r: r.bound_operator if "total" not in label
                                         else r.bound_analytic)
                values = np.array([fn(r) for r in subset if floor(r) > BOUND_FLOOR])
                print(f"   {label:<55} {describe(values)}")


def write_csv(rows: list[Row], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(Row)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)


def plot(rows: list[Row], path: Path) -> None:
    """Measured error vs the bound, at h = 0.5 (the quench field), thermal and worst state."""
    figure, axes_list = plt.subplots(1, 3, figsize=(14, 4.4))
    for axes, observable in zip(axes_list, ("energy", "magnetization_x", "zz_correlation")):
        for order in ORDERS:
            subset = [r for r in rows if (r.order, r.observable, r.h, r.time)
                      == (order, observable, 0.5, 2.0)]
            steps = [r.steps for r in subset]
            axes.loglog(steps, [r.bound_analytic for r in subset], color=COLORS[order],
                        linestyle="--", label=f"{order}: analytic bound")
            axes.loglog(steps, [r.worst_state for r in subset], color=COLORS[order],
                        linestyle="-.", label=f"{order}: worst state")
            axes.loglog(steps, [max(r.measured_thermal, 1e-17) for r in subset], color=COLORS[order],
                        marker="o", label=f"{order}: thermal state")
        axes.set_xlabel("Trotter steps n")
        axes.set_title(observable)
        axes.grid(True, alpha=0.3)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
    axes_list[0].set_ylabel("|<O>_Trotter - <O>_exact|")
    handles, labels = axes_list[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.suptitle("Observable error vs bound, h = 0.5, t = 2.0", color=TEXT_SECONDARY)
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> int:
    rows = run()
    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(rows, RESULTS_DIR / "bound_tightness.csv")
    plot(rows, RESULTS_DIR / "bound_tightness.png")
    print_summary(rows)
    problems = violations(rows)
    print(f"\nviolations of the inequality chain: {len(problems)}")
    for problem in problems[:10]:
        print("  ", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
