"""Parameter sweep for the chain study: does the budget / structure result depend on (h, t)?

Run from the project root:  python -m experiments.chain_sweep

For every (N, boundary, order, n, h, t) it (a) optimizes the Trotter circuit and checks the gate-count
prediction of `experiments.chain_scaling` and the agreement of the optimized circuit with the original on
random states, and (b) compares the observable error of the circuit with the analytic budget
2 ||O|| eps_T(n). J = 1. Exits with status 1 on any failure.
"""

import csv
import sys
from dataclasses import asdict, dataclass, fields

import numpy as np

from experiments.chain_scaling import (
    OBSERVABLES,
    commutator_norms,
    predicted_gates_after,
)
from experiments.trotter_comparison import RESULTS_DIR
from src.circuits.chain import chain_bonds, chain_trotter_circuit
from src.compiler import optimize
from src.physics.chain import (
    chain_hamiltonian,
    exact_state,
    field_term,
    interaction_term,
    operator_norm_sparse,
    zero_state,
)
from src.verification.statevector import apply_circuit, haar_random_vector, random_state_agreement

J = 1.0
SIZES = (3, 4, 6, 8)
H_GRID = (0.25, 0.5, 1.0, 2.0)
T_GRID = (0.5, 1.0, 2.0)
STEPS = (1, 2, 4, 8, 16, 32)
AGREEMENT_TOL = 1e-8
RELATIVE_SLACK = 1e-9
BOUND_FLOOR = 1e-12


@dataclass(frozen=True)
class SweepRow:
    num_spins: int
    periodic: bool
    order: int
    steps: int
    h: float
    t: float
    state: str
    observable: str
    trotter_error: float
    compilation_error: float
    bound_analytic: float
    ratio_to_bound: float
    gates_after: int
    predicted_gates_after: int
    random_state_error: float


def analytic_epsilon(order: int, norms: dict[str, float], h: float, t: float, steps: int) -> float:
    """Same bounds as `experiments.chain_scaling.analytic_epsilon`, for arbitrary (J, h, t)."""
    if order == 1:
        return t**2 * J * h * norms["AF"] / (2 * steps)
    return t**3 / steps**2 * (J**2 * h * norms["AAF"] / 12 + J * h**2 * norms["FFA"] / 24)


def run(sizes=SIZES, h_grid=H_GRID, t_grid=T_GRID, steps_grid=STEPS) -> list[SweepRow]:
    rng = np.random.default_rng(20260103)
    rows = []
    for n_spins in sizes:
        for periodic in (False, True):
            bonds = len(chain_bonds(n_spins, periodic))
            norms = commutator_norms(n_spins, periodic)
            states = {"all_up": zero_state(n_spins), "haar_random": haar_random_vector(n_spins, rng)}
            for h in h_grid:
                hamiltonian = chain_hamiltonian(n_spins, J, h, periodic)
                operators = {"energy": hamiltonian, "magnetization_x": field_term(n_spins) / n_spins,
                             "zz_correlation": interaction_term(n_spins, periodic) / bonds}
                norms_op = {k: operator_norm_sparse(op) for k, op in operators.items()}
                for t in t_grid:
                    exact = {s: exact_state(psi, hamiltonian, t) for s, psi in states.items()}
                    for order in (1, 2):
                        for steps in steps_grid:
                            circuit = chain_trotter_circuit(n_spins, J, h, t, steps, order, periodic)
                            optimized = optimize(circuit, verify=False).optimized
                            agreement = random_state_agreement(circuit, optimized)
                            predicted = predicted_gates_after(n_spins, periodic, order, steps)
                            eps = analytic_epsilon(order, norms, h, t, steps)
                            for s, psi in states.items():
                                original_state = apply_circuit(circuit, psi)
                                optimized_state = apply_circuit(optimized, psi)
                                for name in OBSERVABLES:
                                    op = operators[name]

                                    def value(v):
                                        return float(np.real(np.vdot(v, op @ v)))

                                    bound = 2 * norms_op[name] * eps
                                    error = abs(value(original_state) - value(exact[s]))
                                    rows.append(SweepRow(
                                        n_spins, periodic, order, steps, h, t, s, name, error,
                                        abs(value(optimized_state) - value(original_state)), bound,
                                        error / bound if bound > 0 else float("nan"),
                                        len(optimized.data), predicted, agreement))
    return rows


def failures(rows: list[SweepRow]) -> list[str]:
    problems = [f"budget violated: {r}" for r in rows
                if r.trotter_error > r.bound_analytic * (1 + RELATIVE_SLACK) + 1e-13]
    problems += [f"gate-count prediction failed: {r}" for r in rows if r.gates_after != r.predicted_gates_after]
    problems += [f"optimized circuit disagrees: {r}" for r in rows if r.random_state_error > AGREEMENT_TOL]
    problems += [f"compilation changed an observable: {r}" for r in rows if r.compilation_error > 1e-8]
    return problems


def main() -> int:
    rows = run()
    RESULTS_DIR.mkdir(exist_ok=True)
    with (RESULTS_DIR / "chain_sweep.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(SweepRow)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)
    usable = [r for r in rows if r.bound_analytic > BOUND_FLOOR]
    print(f"rows: {len(rows)}  (bound above floor: {len(usable)})")
    print(f"max error/budget: {max(r.ratio_to_bound for r in usable):.3f}")
    for order in (1, 2):
        for h in H_GRID:
            sub = [r.ratio_to_bound for r in usable if r.order == order and r.h == h]
            print(f"  order {order} h={h:<4} median {np.median(sub):.3f} max {max(sub):.3f}")
    problems = failures(rows)
    print(f"failures: {len(problems)}")
    for p in problems[:10]:
        print("  ", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
