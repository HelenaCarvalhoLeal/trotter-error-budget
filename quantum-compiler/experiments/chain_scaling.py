"""Scaling the compiler study from 2 spins to Ising chains of up to 12 spins.

Run from the project root:  python -m experiments.chain_scaling

Two questions, answered without dense matrices beyond N = 8:

1. Structure. The two-spin result says first-order Trotter circuits do not
   shrink and Strang circuits shrink exactly by the merged boundary half steps.
   For a chain with B bonds and N spins the same argument predicts

       first order : gates unchanged            (3 B n + N n)
       second order: gates 3 B n + (n + 1) N    (N (n - 1) gates removed)

   and the same CX count, for either bond order. The experiment tests this
   prediction on every row (`matches_prediction`).

2. Error budget. For the chain, the observable error is compared with the
   analytic bound 2 ||O|| eps(n, t) built from commutator norms. Exact states
   come from a sparse Krylov action, circuit states from state-vector
   simulation. Optimized circuits are compared with the originals on random
   states ("random-state agreement": evidence, not a proof), and for N <= 8
   additionally with dense unitaries.

Exits with status 1 if a prediction fails, an agreement exceeds its tolerance,
or an observable error exceeds its bound.
"""

import csv
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from experiments.trotter_comparison import RESULTS_DIR
from src.circuits.chain import BOND_ORDERS, chain_bonds, chain_trotter_circuit
from src.compiler import optimize
from src.physics.chain import (
    chain_hamiltonian,
    commutator_norm,
    exact_state,
    field_term,
    interaction_term,
    operator_norm_sparse,
    zero_state,
)
from src.verification.equivalence import circuit_to_unitary, phase_aligned_error
from src.verification.statevector import apply_circuit, haar_random_vector, random_state_agreement

J = 1.0
H_FIELD = 0.5
TIME = 1.0
SIZES = (2, 3, 4, 6, 8, 10, 12)
STEPS = (1, 2, 4, 8, 16, 32)
DENSE_MAX_SPINS = 8  # dense unitaries only up to here (256 x 256)
ATOL = 1e-8
AGREEMENT_TOL = 1e-8
RELATIVE_SLACK = 1e-9
BOUND_FLOOR = 1e-12
COLORS = {"1st": "#257de0", "2nd": "#f47230"}
TEXT_SECONDARY = "#666666"
STATES = ("all_up", "haar_random")
OBSERVABLES = ("energy", "magnetization_x", "zz_correlation")


@dataclass(frozen=True)
class StructureRow:
    num_spins: int
    periodic: bool
    bond_order: str
    order: int
    steps: int
    gates_before: int
    gates_after: int
    predicted_gates_after: int
    cx_before: int
    cx_after: int
    depth_before: int
    depth_after: int
    cost_reduction_pct: float
    matches_prediction: bool
    random_state_error: float
    dense_phase_aligned_error: float | None
    runtime_ms: float


@dataclass(frozen=True)
class ObservableRow:
    num_spins: int
    periodic: bool
    order: int
    steps: int
    state: str
    observable: str
    exact: float
    original: float
    optimized: float
    trotter_error: float
    compilation_error: float
    operator_norm: float
    eps_analytic: float
    bound_analytic: float
    ratio_to_bound: float


def predicted_gates_after(num_spins: int, periodic: bool, order: int, steps: int) -> int:
    bonds = len(chain_bonds(num_spins, periodic))
    interaction = 3 * bonds * steps
    return interaction + (num_spins * steps if order == 1 else num_spins * (steps + 1))


def structure_rows() -> list[StructureRow]:
    rows = []
    for n_spins in SIZES:
        for periodic in (False, True):
            if periodic and n_spins < 3:
                continue
            for bond_order in BOND_ORDERS:
                for order in (1, 2):
                    for steps in STEPS:
                        circuit = chain_trotter_circuit(n_spins, J, H_FIELD, TIME, steps, order,
                                                        periodic, bond_order)
                        dense = n_spins <= DENSE_MAX_SPINS
                        result = optimize(circuit, atol=ATOL, verify=dense)
                        predicted = predicted_gates_after(n_spins, periodic, order, steps)
                        rows.append(StructureRow(
                            num_spins=n_spins, periodic=periodic, bond_order=bond_order, order=order,
                            steps=steps, gates_before=result.original_cost.gates,
                            gates_after=result.optimized_cost.gates, predicted_gates_after=predicted,
                            cx_before=result.original_cost.two_qubit_gates,
                            cx_after=result.optimized_cost.two_qubit_gates,
                            depth_before=result.original_cost.depth, depth_after=result.optimized_cost.depth,
                            cost_reduction_pct=100 * result.cost_reduction,
                            matches_prediction=(result.optimized_cost.gates == predicted
                                                and result.optimized_cost.two_qubit_gates
                                                == result.original_cost.two_qubit_gates),
                            random_state_error=random_state_agreement(result.original, result.optimized),
                            dense_phase_aligned_error=(result.verification.phase_aligned_error
                                                       if result.verification else None),
                            runtime_ms=1000 * result.runtime_seconds,
                        ))
    return rows


def analytic_epsilon(order: int, norms: dict[str, float], t: float, steps: int) -> float:
    """Commutator bound; `norms` hold ||[A,F]||, ||[A,[A,F]]||, ||[F,[F,A]]|| for A = sum ZZ, F = sum X."""
    if order == 1:
        return t**2 * J * H_FIELD * norms["AF"] / (2 * steps)
    return t**3 / steps**2 * (J**2 * H_FIELD * norms["AAF"] / 12 + J * H_FIELD**2 * norms["FFA"] / 24)


def commutator_norms(num_spins: int, periodic: bool) -> dict[str, float]:
    a, f = interaction_term(num_spins, periodic), field_term(num_spins)
    af = a @ f - f @ a
    return {"AF": commutator_norm(a, f),
            "AAF": operator_norm_sparse(a @ af - af @ a),
            "FFA": operator_norm_sparse(f @ (f @ a - a @ f) - (f @ a - a @ f) @ f)}


def observable_rows(rng: np.random.Generator) -> list[ObservableRow]:
    rows = []
    for n_spins in SIZES:
        for periodic in (False, True):
            if periodic and n_spins < 3:
                continue
            hamiltonian = chain_hamiltonian(n_spins, J, H_FIELD, periodic)
            bonds = len(chain_bonds(n_spins, periodic))
            operators = {"energy": hamiltonian, "magnetization_x": field_term(n_spins) / n_spins,
                         "zz_correlation": interaction_term(n_spins, periodic) / bonds}
            norms_op = {name: operator_norm_sparse(op) for name, op in operators.items()}
            norms = commutator_norms(n_spins, periodic)
            initial = {"all_up": zero_state(n_spins), "haar_random": haar_random_vector(n_spins, rng)}
            for state_name, psi in initial.items():
                exact = exact_state(psi, hamiltonian, TIME)
                for order in (1, 2):
                    for steps in STEPS:
                        circuit = chain_trotter_circuit(n_spins, J, H_FIELD, TIME, steps, order, periodic)
                        optimized = optimize(circuit, verify=False).optimized
                        original_state = apply_circuit(circuit, psi)
                        optimized_state = apply_circuit(optimized, psi)
                        eps = analytic_epsilon(order, norms, TIME, steps)
                        for name, op in operators.items():
                            value = lambda s: float(np.real(np.vdot(s, op @ s)))
                            bound = 2 * norms_op[name] * eps
                            error = abs(value(original_state) - value(exact))
                            rows.append(ObservableRow(
                                num_spins=n_spins, periodic=periodic, order=order, steps=steps,
                                state=state_name, observable=name, exact=value(exact),
                                original=value(original_state), optimized=value(optimized_state),
                                trotter_error=error,
                                compilation_error=abs(value(optimized_state) - value(original_state)),
                                operator_norm=norms_op[name], eps_analytic=eps, bound_analytic=bound,
                                ratio_to_bound=error / bound if bound > 0 else float("nan")))
    return rows


def dense_epsilon_ratios() -> list[dict]:
    """True ||U - V||_op over the analytic epsilon, for N <= DENSE_MAX_SPINS (commutator looseness)."""
    from scipy.linalg import expm

    out = []
    for n_spins in (n for n in SIZES if n <= DENSE_MAX_SPINS):
        for periodic in (False, True):
            if periodic and n_spins < 3:
                continue
            exact = expm(-1j * TIME * chain_hamiltonian(n_spins, J, H_FIELD, periodic).toarray())
            norms = commutator_norms(n_spins, periodic)
            for order in (1, 2):
                for steps in STEPS:
                    approx = circuit_to_unitary(chain_trotter_circuit(n_spins, J, H_FIELD, TIME, steps,
                                                                    order, periodic))
                    overlap = np.vdot(approx, exact)
                    approx = approx * (overlap / abs(overlap))
                    eps_true = float(np.linalg.norm(exact - approx, 2))
                    out.append({"num_spins": n_spins, "periodic": periodic, "order": order, "steps": steps,
                                "eps_operator": eps_true,
                                "eps_analytic": analytic_epsilon(order, norms, TIME, steps),
                                "ratio": eps_true / analytic_epsilon(order, norms, TIME, steps)})
    return out


def failures(structure: list[StructureRow], observables: list[ObservableRow], epsilons: list[dict]) -> list[str]:
    problems = [f"prediction failed: {r}" for r in structure if not r.matches_prediction]
    problems += [f"random-state agreement {r.random_state_error:.2e}: {r}" for r in structure
                 if r.random_state_error > AGREEMENT_TOL]
    problems += [f"dense error: {r}" for r in structure
                 if r.dense_phase_aligned_error is not None and r.dense_phase_aligned_error > ATOL]
    problems += [f"observable error above bound: {r}" for r in observables
                 if r.trotter_error > r.bound_analytic * (1 + RELATIVE_SLACK) + 1e-13]
    problems += [f"compilation changed an observable: {r}" for r in observables
                 if r.compilation_error > 1e-8]
    problems += [f"true epsilon above analytic: {e}" for e in epsilons if e["ratio"] > 1 + RELATIVE_SLACK]
    return problems


def write_csv(rows: list, path: Path, row_type=None) -> None:
    names = [f.name for f in fields(row_type)] if row_type else list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(asdict(r) if row_type else r for r in rows)


def print_summary(structure: list[StructureRow], observables: list[ObservableRow], epsilons: list[dict]) -> None:
    print(f"J={J}, h={H_FIELD}, t={TIME}; sizes {SIZES}; steps {STEPS}")
    print(f"\nstructure rows: {len(structure)}, predictions matched: "
          f"{sum(r.matches_prediction for r in structure)}")
    print(f"max random-state agreement error: {max(r.random_state_error for r in structure):.2e}")
    dense = [r.dense_phase_aligned_error for r in structure if r.dense_phase_aligned_error is not None]
    print(f"max dense phase-aligned error (N <= {DENSE_MAX_SPINS}): {max(dense):.2e}")
    print("\nsecond order, cost reduction % (n = 32), open chain, sequential bonds:")
    for n_spins in SIZES:
        r = next(r for r in structure if (r.num_spins, r.periodic, r.bond_order, r.order, r.steps)
                 == (n_spins, False, "sequential", 2, 32))
        print(f"  N={n_spins:<2} gates {r.gates_before}->{r.gates_after}  CX {r.cx_before}->{r.cx_after}  "
              f"depth {r.depth_before}->{r.depth_after}  cost -{r.cost_reduction_pct:.2f}%")
    print("\nfirst-order cost reduction %, all rows: max "
          f"{max(r.cost_reduction_pct for r in structure if r.order == 1):.2f}")
    depth_diff = [(r.num_spins, r.depth_after) for r in structure
                  if (r.periodic, r.order, r.steps) == (False, 2, 32) and r.bond_order == "even_odd"]
    print("depth after, order 2, n=32, open, even_odd:", depth_diff)
    print("\nobservable error / analytic bound (over n in STEPS at t = TIME, by N):")
    for order in (1, 2):
        for state in STATES:
            line = []
            for n_spins in SIZES:
                subset = [r.ratio_to_bound for r in observables
                          if (r.order, r.state, r.num_spins) == (order, state, n_spins)
                          and r.bound_analytic > BOUND_FLOOR]
                line.append(f"N={n_spins}: {np.median(subset):.3f}/{max(subset):.3f}")
            print(f"  order {order} {state:<11} median/max  " + "  ".join(line))
    print("\ncommutator looseness eps_op / eps_analytic (N <= 8), median/max by N:")
    for order in (1, 2):
        line = []
        for n_spins in (n for n in SIZES if n <= DENSE_MAX_SPINS):
            values = [e["ratio"] for e in epsilons if (e["order"], e["num_spins"]) == (order, n_spins)]
            line.append(f"N={n_spins}: {np.median(values):.3f}/{max(values):.3f}")
        print(f"  order {order}  " + "  ".join(line))


def plot(structure: list[StructureRow], observables: list[ObservableRow], path: Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for order in (1, 2):
        sub = [r for r in structure if (r.periodic, r.bond_order, r.order, r.steps)
               == (False, "sequential", order, 32)]
        left.plot([r.num_spins for r in sub], [r.cost_reduction_pct for r in sub], marker="o",
                  color=COLORS["1st" if order == 1 else "2nd"], label=f"{'1st' if order == 1 else '2nd'} order")
    left.set_xlabel("Spins N")
    left.set_ylabel("Cost reduction (%)")
    left.set_title("Compiler gain, open chain, n = 32")
    left.legend(frameon=False)
    for order in (1, 2):
        sub = [r for r in observables if (r.order, r.state, r.observable, r.steps, r.periodic)
               == (order, "all_up", "magnetization_x", 8, False)]
        right.semilogy([r.num_spins for r in sub], [r.trotter_error for r in sub], marker="o",
                       color=COLORS["1st" if order == 1 else "2nd"], label=f"{order}: measured")
        right.semilogy([r.num_spins for r in sub], [r.bound_analytic for r in sub], linestyle="--",
                       color=COLORS["1st" if order == 1 else "2nd"], label=f"{order}: analytic bound")
    right.set_xlabel("Spins N")
    right.set_ylabel("|<m_x>_Trotter - <m_x>_exact|")
    right.set_title("Observable error vs bound, n = 8, t = 1")
    right.legend(frameon=False)
    for axes in (left, right):
        axes.grid(True, alpha=0.3)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
    figure.suptitle(f"Ising chain, J = {J}, h = {H_FIELD}", color=TEXT_SECONDARY)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> int:
    rng = np.random.default_rng(20260102)
    structure = structure_rows()
    observables = observable_rows(rng)
    epsilons = dense_epsilon_ratios()
    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(structure, RESULTS_DIR / "chain_structure.csv", StructureRow)
    write_csv(observables, RESULTS_DIR / "chain_observables.csv", ObservableRow)
    write_csv(epsilons, RESULTS_DIR / "chain_epsilon.csv")
    plot(structure, observables, RESULTS_DIR / "chain_scaling.png")
    print_summary(structure, observables, epsilons)
    problems = failures(structure, observables, epsilons)
    print(f"\nfailures: {len(problems)}")
    for problem in problems[:10]:
        print("  ", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
