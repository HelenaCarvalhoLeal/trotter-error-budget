"""Approximate compilation: the budget when the compilation error is no longer negligible.

Run from the project root:  python -m experiments.approximate_compilation

The exact compiler adds ~1e-14 to the error, so the compilation term of the budget never matters. Here the
compiler rounds every rotation angle to a multiple of 2*pi / 2**bits (a model of finite-precision rotation
synthesis; `src.compiler.approximate`), whose error has the analytic bound  G * pi / 2**(bits + 1)  with G the
number of rotations. Sweeping `bits` moves the compilation term from far above the Trotter term to far below it.

For each circuit V (n Trotter steps) and each `bits`, with W the quantized circuit:

* eps_T   analytic Trotter bound; eps_T_true = ||U - V|| (dense)
* eps_c   analytic quantization bound; eps_c_true = ||V - W|| (dense, phase aligned)
* measured error of three observables on two states, and the worst-state error ||W^dag O W - U^dag O U||
* budget  2 ||O|| (eps_T + eps_c)

Two modes: `raw` quantizes the Trotter circuit as emitted; `compiled` first applies the exact rewriting
(`optimize`), which removes rotations and therefore lowers G and the bound. Exits with status 1 if the budget
is violated.
"""

import csv
import math
import sys
from dataclasses import asdict, dataclass, fields

import numpy as np
from scipy.linalg import expm

from experiments.chain_scaling import OBSERVABLES, analytic_epsilon, commutator_norms, H_FIELD, J, TIME
from experiments.trotter_comparison import RESULTS_DIR
from src.circuits.chain import chain_bonds, chain_trotter_circuit
from src.compiler import optimize
from src.compiler.approximate import quantize_rotations, rotation_count, rotation_error_bound
from src.physics.chain import (
    chain_hamiltonian,
    exact_state,
    field_term,
    interaction_term,
    operator_norm_sparse,
    zero_state,
)
from src.verification.equivalence import circuit_to_unitary
from src.verification.statevector import apply_circuit, haar_random_vector

SIZES = (2, 4, 6)
STEPS = (4, 16, 64)
BITS = (3, 4, 5, 6, 8, 10, 12, 16, 20, 24)
MODES = ("raw", "compiled")
RELATIVE_SLACK = 1e-9


@dataclass(frozen=True)
class Row:
    num_spins: int
    order: int
    steps: int
    mode: str
    bits: int
    rotations: int
    gates_before_quantization: int
    gates_after_quantization: int
    eps_trotter_analytic: float
    eps_trotter_true: float
    eps_comp_analytic: float
    eps_comp_true: float
    state: str
    observable: str
    operator_norm: float
    measured_error: float
    worst_state_error: float
    budget: float


def phase_aligned(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    overlap = np.vdot(candidate, reference)
    return candidate * (overlap / abs(overlap) if abs(overlap) > 0 else 1.0)


def run() -> list[Row]:
    rng = np.random.default_rng(20260104)
    rows = []
    for n_spins in SIZES:
        bonds = len(chain_bonds(n_spins, False))
        hamiltonian = chain_hamiltonian(n_spins, J, H_FIELD)
        exact_unitary = expm(-1j * TIME * hamiltonian.toarray())
        operators = {"energy": hamiltonian, "magnetization_x": field_term(n_spins) / n_spins,
                     "zz_correlation": interaction_term(n_spins) / bonds}
        dense_ops = {k: v.toarray() for k, v in operators.items()}
        norms_op = {k: operator_norm_sparse(v) for k, v in operators.items()}
        norms = commutator_norms(n_spins, False)
        states = {"all_up": zero_state(n_spins), "haar_random": haar_random_vector(n_spins, rng)}
        exact = {s: exact_state(psi, hamiltonian, TIME) for s, psi in states.items()}
        for order in (1, 2):
            for steps in STEPS:
                trotter = chain_trotter_circuit(n_spins, J, H_FIELD, TIME, steps, order)
                v_unitary = phase_aligned(exact_unitary, circuit_to_unitary(trotter))
                eps_t_true = float(np.linalg.norm(exact_unitary - v_unitary, 2))
                eps_t = analytic_epsilon(order, norms, TIME, steps)
                for mode in MODES:
                    base = optimize(trotter, verify=False).optimized if mode == "compiled" else trotter
                    for bits in BITS:
                        quantized = quantize_rotations(base, bits)
                        w_unitary = phase_aligned(v_unitary, circuit_to_unitary(quantized))
                        eps_c_true = float(np.linalg.norm(v_unitary - w_unitary, 2))
                        eps_c = rotation_error_bound(base, bits)
                        gates_after = len(optimize(quantized, verify=False).optimized.data)
                        w_exact_phase = phase_aligned(exact_unitary, circuit_to_unitary(quantized))
                        for state_name, psi in states.items():
                            w_state = apply_circuit(quantized, psi)
                            for name in OBSERVABLES:
                                op = operators[name]
                                measured = abs(float(np.real(np.vdot(w_state, op @ w_state)))
                                               - float(np.real(np.vdot(exact[state_name], op @ exact[state_name]))))
                                dense = dense_ops[name]
                                heis = (w_exact_phase.conj().T @ dense @ w_exact_phase
                                        - exact_unitary.conj().T @ dense @ exact_unitary)
                                rows.append(Row(
                                    n_spins, order, steps, mode, bits, rotation_count(base), len(base.data),
                                    gates_after, eps_t, eps_t_true, eps_c, eps_c_true, state_name, name,
                                    norms_op[name], measured, float(np.linalg.norm(heis, 2)),
                                    2 * norms_op[name] * (eps_t + eps_c)))
    return rows


def failures(rows: list[Row]) -> list[str]:
    problems = [f"budget violated: {r}" for r in rows
                if r.measured_error > r.budget * (1 + RELATIVE_SLACK) + 1e-13]
    problems += [f"worst-state error above budget: {r}" for r in rows
                 if r.worst_state_error > r.budget * (1 + RELATIVE_SLACK) + 1e-13]
    problems += [f"quantization error above its analytic bound: {r}" for r in rows
                 if r.eps_comp_true > r.eps_comp_analytic * (1 + RELATIVE_SLACK) + 1e-12]
    problems += [f"Trotter error above its analytic bound: {r}" for r in rows
                 if r.eps_trotter_true > r.eps_trotter_analytic * (1 + RELATIVE_SLACK) + 1e-12]
    return problems


def crossover_bits(rows: list[Row], n_spins: int, order: int, steps: int, mode: str) -> int | None:
    """Smallest `bits` whose analytic quantization bound is below the analytic Trotter bound."""
    sub = sorted({(r.bits, r.eps_comp_analytic, r.eps_trotter_analytic) for r in rows
                  if (r.num_spins, r.order, r.steps, r.mode) == (n_spins, order, steps, mode)})
    return next((b for b, c, t in sub if c <= t), None)


def main() -> int:
    rows = run()
    RESULTS_DIR.mkdir(exist_ok=True)
    with (RESULTS_DIR / "approximate_compilation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(Row)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)
    print(f"rows: {len(rows)}")
    for order in (1, 2):
        for steps in STEPS:
            print(f"order {order} n={steps}: crossover bits (analytic eps_c <= eps_T), N=4 raw/compiled: "
                  f"{crossover_bits(rows, 4, order, steps, 'raw')}/{crossover_bits(rows, 4, order, steps, 'compiled')}")
    problems = failures(rows)
    print(f"failures: {len(problems)}")
    for p in problems[:8]:
        print("  ", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
