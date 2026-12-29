# Mini quantum compiler for spin-system simulation

## Context

A small, home-grown quantum circuit optimizer applied to the simulation of
physical systems, developed for a Statistical Mechanics II course and inspired
by *Quartz: Superoptimization of Quantum Circuits* (Xu et al., PLDI 2022,
[doi:10.1145/3519939.3523433](https://doi.org/10.1145/3519939.3523433)).

**Scientific goal:** measure how much compilation can reduce the gate count and
depth of spin-dynamics circuits without changing the operator they implement.

**Current stage:** stage 4.

1. Exact reference, first- and second-order Trotter circuits, verification
   metrics.
2. Rule-based optimizer with verified rewrites.
3. Canonical-ensemble thermodynamics, a thermal quench, and validation that
   compilation preserves physical predictions.

4. Ising chains of 2 to 12 spins, an error budget for observables, a
   comparison with Qiskit and tket, and approximate compilation (rounded
   rotation angles). These experiments support the paper in `../paper/`.

Rule discovery and hardware-aware compilation are not implemented.

## Physical model

Two spins-1/2, transverse-field Ising model, natural units (hbar = 1):

    H = -J (Z x Z) - h (X x I + I x X)
    U(t) = exp(-i H t)

`J` is the spin-spin coupling and `h` the transverse field. `H` is symmetric
under spin exchange, so Qiskit's little-endian qubit ordering does not affect
its matrix.

## Statistical mechanics (stage 3)

Natural units, hbar = k_B = 1, beta = 1/T. Code: `src/physics/thermodynamics.py`,
`density.py`, `observables.py`, `quench.py`.

### Canonical ensemble

    Z(beta) = Tr exp(-beta H),    rho(beta) = exp(-beta H) / Z,    F = -T ln Z
    U = Tr(rho H),    S = -Tr(rho ln rho),    C = dU/dT = beta^2 (<H^2> - <H>^2)

Everything is computed from the spectral decomposition of `H` (`numpy.linalg.eigh`),
with energies shifted by the ground-state energy so that `exp(-beta (E_k - E_0))`
never overflows (tested up to beta = 1e4). `beta = inf` (T = 0) gives the
uniform mixture over the ground space.

The spectrum is known in closed form, `{-L, -J, +J, +L}` with
`L = sqrt(J^2 + 4 h^2)`, so

    Z = 2 cosh(beta J) + 2 cosh(beta L).

The tests compare `Z` and `U` with these formulas.

### Observables

| Observable | Operator | Remark |
|---|---|---|
| Energy | `H` (after a quench: `H_f`) | |
| Entropy | `-Tr(rho ln rho)` | not linear in rho |
| Transverse magnetization | `m_x = (X1 + X2) / 2` | along the field |
| Longitudinal magnetization | `m_z = (Z1 + Z2) / 2` | **zero by symmetry** |
| Spin correlation | `Z1 Z2` | |

`m_z = 0` is exact, not a numerical accident. The global spin flip `X1 X2`
commutes with `H`, with the thermal state, with the quench and with every
Trotter gate (`ZZ` and `X` rotations), while it anticommutes with `Z1 + Z2`. With
two spins and no longitudinal field there is no spontaneous magnetization, so
order shows up in `<Z1 Z2>` instead.

### Quench

The Gibbs state of a Hamiltonian commutes with that Hamiltonian, so
`U rho_beta U^dag = rho_beta` and nothing evolves. To get non-trivial dynamics
the field is changed suddenly:

    rho(0) = exp(-beta H(J, h_i)) / Z_i,    rho(t) = U(t) rho(0) U(t)^dag,    U(t) = exp(-i H(J, h_f) t)

Parameters: `J = 1`, `h_i = 2.0 -> h_f = 0.5` (the field of the Trotter
circuits), `T = 1`. The exact evolution conserves `Tr rho`, `S`, the purity and
`<H_f>`, but not `<H_i>`. With `J = 1`, `h_f = 0.5` conservation of
`<H_f> = -<Z1 Z2> - 2 h_f <m_x>` means `m_x(t) + <Z1Z2>(t)` is constant.

A circuit acts on the state through its unitary, `rho -> V rho V^dag`.
`circuit_to_unitary(circuit, big_endian=True)` returns it in the `np.kron` qubit
order used by `src/physics`. The global phase cancels.

### Two error sources

For an observable `O` at time `t`:

| Error | Definition | Expected size |
|---|---|---|
| **Trotter error** | `|<O>_original circuit - <O>_exact|` | physics approximation, O(dt) or O(dt^2) |
| **Compilation error** | `|<O>_optimized - <O>_original|` | must vanish within tolerance |

The compilation tolerance follows from unitary equivalence. If the original `U`
and optimized `V` satisfy `min_phi ||U - e^{i phi} V||_F <= eps`, then for any
state

    |<O>_U - <O>_V| <= ||O||_op ||U rho U^dag - V rho V^dag||_1 <= 2 ||O||_op eps.

With `eps = 1e-8` the bound is `2e-8` for `m_x`, `m_z` and `Z1Z2` (norm 1) and
`2 sqrt(2) e-8 = 2.8e-8` for `H_f` (norm `L = sqrt(2)`)
(`verification.equivalence.observable_error_bound`). The entropy is unitarily
invariant, so both circuits give `S(rho(0))`; we require agreement to `1e-12`.

## Trotter circuits

With `A = -h (X0 + X1)` (field), `B = -J Z0 Z1` (interaction), `n` steps and
`dt = t / n`. Qiskit conventions: `RZ(a) = exp(-i a Z/2)`, `RX(a) = exp(-i a X/2)`.
In the formulas the rightmost factor acts first.

**First order** (`trotter_circuit`), error O(t^2 / n):

    U(t) ~ [ exp(-i A dt) exp(-i B dt) ]^n
    step: CX(0,1)  RZ(-2 J dt, 1)  CX(0,1)  RX(-2 h dt, 0)  RX(-2 h dt, 1)

5 gates, 2 CX, depth 4 per step.

**Second order, Strang splitting** (`second_order_trotter_circuit`), error
O(t^3 / n^2):

    U(t) ~ [ exp(-i A dt/2) exp(-i B dt) exp(-i A dt/2) ]^n
    step: RX(-h dt) x2   CX  RZ(-2 J dt, 1)  CX   RX(-h dt) x2

7 gates, 2 CX, depth 5 per step. The half steps at the boundary between two
steps are emitted as separate gates (two RX in a row on each qubit). Merging
them is the optimizer's job, not the generator's.

## Optimizer architecture

    QuantumCircuit --from_qiskit--> GateSequence --rules/engine--> GateSequence --to_qiskit--> QuantumCircuit
                                                                                              |
                                          verification.compare_circuits(original, optimized) <+

| Module | Responsibility |
|---|---|
| `src/compiler/ir.py` | Immutable `Gate` / `GateSequence` (gates + global phase); lossless conversion to and from Qiskit |
| `src/compiler/commutation.py` | Sufficient condition for two gates to commute |
| `src/compiler/rules.py` | `RewriteRule` interface and the four rules |
| `src/compiler/cost.py` | Gate count, CX count, depth, weighted cost |
| `src/compiler/engine.py` | `optimize()`: iterative rewriting, verification, report |

**Engine.** Each iteration applies every rule, in a fixed order, in a
left-to-right sweep. A rewrite is accepted only if it strictly lowers the cost;
after an accepted rewrite the same position is tried again. The engine stops at
a fixed point (an iteration without accepted rewrites) or at `max_iterations`
(default 100). It is deterministic: no randomness, fixed rule and scan order.
The input circuit is copied and never modified.

**Cost.** `cost = gates + 9 * CX + depth` (`CostWeights`), so a CX weighs ten
times a single-qubit gate. This is a hardware-agnostic convention.

**Verification.** By default `optimize()` compares the original and optimized
unitaries with `verification.equivalence.compare_circuits`, with tolerance
`atol = 1e-8` on the phase-aligned Frobenius error. The result
(`OptimizationResult.verification`) records whether they are equivalent, the
error and the process fidelity. With `strict=True` a failure raises
`EquivalenceError`. The benchmark exits with status 1 if any circuit fails.

### Supported rules

| Rule (`name`) | Rewrite |
|---|---|
| `null_gate_removal` | remove `id` and `R(theta)` with theta = 0 mod 2*pi (R(2*pi) = -I adds pi to the global phase) |
| `self_inverse_cancellation` | `G ... G -> (nothing)` for G in {X, Y, Z, H, CX}, same qubits (CX: same control and target) |
| `inverse_rotation_cancellation` | `R(a) ... R(b) -> (nothing)` about the same axis when a + b = 0 mod 2*pi |
| `rotation_fusion` | `R(a) ... R(b) -> R(a + b)` for RX, RY, RZ on the same qubit |

Rules are applied in this order. Every rule is exact: the optimizer tracks the
global phase, so optimized circuits match the original even *including* global
phase.

**Non-adjacent pairs.** `...` above means the partner need not be adjacent. A
partner further along is accepted if every gate in between that shares a qubit
commutes with it. Commutation (`commutation.py`) uses a sufficient criterion:
each gate is diagonal in a per-qubit basis (Z for Z/RZ and the CX control,
X for X/RX and the CX target, Y for Y/RY; H has none). Two gates commute if
they use the same basis on every qubit they share. For example, RZ on a CX
control and RX on a CX target commute with that CX. A test checks this against
matrix commutators for every pair of supported gates on three qubits.

**Adding a rule.** Subclass `RewriteRule`, implement
`rewrite(circuit, index) -> GateSequence | None`, and pass it to
`optimize(circuit, rules=[...])`.

Supported input: bound, measurement-free circuits of X, Y, Z, H, CX, RX, RY,
RZ and ID. Anything else raises `UnsupportedGateError`.

## Layout

    src/physics/ising.py             Hamiltonian, exact evolution, spin operators
    src/physics/thermodynamics.py    canonical ensemble: Z, rho, F, U, C
    src/physics/density.py           evolution, expectation, entropy, purity, trace distance
    src/physics/observables.py       Ising observables of a state
    src/physics/quench.py            thermal quench protocol
    src/circuits/trotter.py          first- and second-order Trotter circuits
    src/circuits/synthetic.py        synthetic benchmark circuits
    src/circuits/chain.py            Trotter circuits of Ising chains (open/periodic, bond orders)
    src/physics/chain.py             sparse chain operators, Krylov evolution, commutator norms
    src/verification/statevector.py  random-state agreement (no dense matrices)
    src/compiler/approximate.py      rotation-angle rounding with an analytic error bound
    src/compiler/                    optimizer (see above)
    src/verification/equivalence.py  unitary extraction, metrics, circuit comparison
    tests/                           pytest suite
    experiments/trotter_comparison.py  stage 1: exact vs first-order Trotter
    experiments/compiler_benchmark.py  stage 2: optimizer benchmark
    experiments/thermodynamics.py      stage 3: equilibrium vs temperature
    experiments/quench_dynamics.py     stage 3: quench, Trotter vs compilation error
    experiments/bound_tightness.py     how tight the observable error bound is (two spins)
    experiments/chain_scaling.py       chains of 2-12 spins: gate-count prediction, budget
    experiments/chain_sweep.py         the same over a grid of h and t
    experiments/baseline_comparison.py ours vs Qiskit (O0-O3) and tket
    experiments/approximate_compilation.py  budget with rounded rotation angles
    results/                         generated CSV and plots

## Installation

Tested with Python 3.12. Run all commands from this directory.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Tests

    python -m pytest

## Reproducing the experiments

    python -m experiments.trotter_comparison
    python -m experiments.compiler_benchmark
    python -m experiments.thermodynamics
    python -m experiments.quench_dynamics
    python -m experiments.bound_tightness
    python -m experiments.chain_scaling              # ~5 min (dense checks up to 8 spins, 12-spin simulation)
    python -m experiments.chain_sweep
    python -m experiments.baseline_comparison        # ~4 min; needs pytket (see requirements.txt)
    python -m experiments.approximate_compilation    # ~30 s

All of these exit with status 1 if a claim they test fails: a violated error
bound, a gate-count prediction that does not hold, or a circuit that is not
equivalent to its input. The paper's numbers, figures and tables are generated
from `results/*.csv` by `../paper/make_assets.py`.

The first two use J = 1.0, h = 0.5, t = 1.0 and steps 1, 2, 4, 8, 16, 32, 64.
`compiler_benchmark` and `quench_dynamics` exit with status 1 if compilation
changes a unitary or an observable beyond tolerance. Outputs in `results/`:

| File | Content |
|---|---|
| `trotter_comparison.csv`, `trotter_error.png`, `process_fidelity.png`, `gate_count.png` | stage 1 |
| `compiler_benchmark.csv` | one row per circuit, before/after metrics |
| `compiler_trotter_costs.png` | gates, CX and depth before/after vs steps |
| `compiler_error_vs_gates.png` | error vs exact evolution against gate count |
| `compiler_synthetic.png` | gates before/after per synthetic circuit |
| `thermodynamics.csv`, `thermodynamics.png` | U, S, C, m_x, m_z, <Z1Z2>, ln Z, F vs T for h/J = 0.25, 0.5, 1, 2 |
| `quench_observables.csv` | one row per (circuit, observable): exact, original, optimized, both errors, bound |
| `quench_dynamics.png` | observables vs time: exact, Trotter 1st/2nd, original/optimized |
| `quench_errors.png` | Trotter error vs compilation error, against time and against steps |
| `bound_tightness.csv`, `.png` | observable error against the budget, worst state and thermal state |
| `chain_structure.csv`, `chain_observables.csv`, `chain_epsilon.csv`, `chain_scaling.png` | chains: gate counts vs prediction, observable error vs budget, true vs analytic Trotter error |
| `chain_sweep.csv` | the chain checks over a grid of h and t |
| `baseline_comparison.csv`, `.png` | ours vs Qiskit and tket on the same circuits |
| `approximate_compilation.csv` | budget with rounded rotation angles |

All values are deterministic except `runtime_ms`.

## Metrics

| Metric | Definition | Notes |
|---|---|---|
| Total gates | number of circuit instructions | |
| CX gates | number of CX | |
| Depth | longest chain of gates sharing qubits | |
| Cost | `gates + 9 * CX + depth` | reduction reported in % |
| Frobenius error | `||U_ref - U||_F` | sensitive to global phase |
| Phase-aligned error | `min_phi ||U_ref - e^(i phi) U||_F` | equivalent if `<= 1e-8` |
| Process fidelity | `|Tr(U_ref^dag U)|^2 / d^2` | ignores global phase; for small errors `1 - F` is quadratic in the error |

Trotter error and compilation error are different things. A Trotter circuit
only *approximates* the exact evolution. An optimized circuit must be
*equivalent* to the unoptimized Trotter circuit. The benchmark reports both: the
error against the exact evolution before and after optimization (identical in
every case) and the equivalence between original and optimized.

## Results

### Stage 1: first-order Trotter vs exact evolution

| Steps | Gates | CX | Depth | Frobenius error | Process fidelity |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 2 | 4 | 1.1303 | 0.706128 |
| 2 | 10 | 4 | 8 | 0.5125 | 0.935408 |
| 4 | 20 | 8 | 16 | 0.2493 | 0.984526 |
| 8 | 40 | 16 | 32 | 0.1238 | 0.996174 |
| 16 | 80 | 32 | 64 | 0.0618 | 0.999046 |
| 32 | 160 | 64 | 128 | 0.0309 | 0.999762 |
| 64 | 320 | 128 | 256 | 0.0154 | 0.999940 |

### Stage 2: optimizer

All 22 optimized circuits are equivalent to their originals; the largest
phase-aligned error is 8.8e-15.

**Synthetic circuits** (known opportunities, expected optimum checked in tests):

| Circuit | Gates | CX | Depth | Cost reduction | Rules applied |
|---|---:|---:|---:|---:|---|
| self_inverse_pairs | 10 → 0 | 2 → 0 | 6 → 0 | 100% | self-inverse ×5 |
| rotation_fusion | 6 → 3 | 0 → 0 | 4 → 2 | 50% | fusion ×3 |
| inverse_rotations | 6 → 0 | 0 → 0 | 4 → 0 | 100% | inverse rotation ×3 |
| null_gates | 5 → 1 | 0 → 0 | 3 → 1 | 75% | null removal ×4 |
| commutation_through_cx | 6 → 2 | 2 → 0 | 5 → 1 | 89.7% | self-inverse ×1, fusion ×2 |
| blocked_by_noncommuting | 7 → 7 | 2 → 2 | 7 → 7 | 0% (control) | none |
| random_2q_seed7 | 60 → 49 | 7 → 5 | 36 → 28 | 23.3% | 7 rewrites |
| random_3q_seed11 | 60 → 53 | 8 → 8 | 26 → 24 | 5.7% | 4 rewrites |

**First-order Trotter:** no reduction for any number of steps (cost
27 → 27 at n = 1 up to 1728 → 1728 at n = 64). There is no pair of gates the
rules can combine. The two CX of a step are separated by RZ on the target, and
the CX of consecutive steps by RX on the control; neither commutes with CX.

**Second-order Trotter:** the rule `rotation_fusion` merges the `2(n-1)`
boundary half steps. The result is `5n + 2` gates and depth `4n + 1`; the CX
count stays `2n`.

| Steps | Gates | Depth | Cost | Reduction | Error vs exact | Runtime |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7 → 7 | 5 → 5 | 30 → 30 | 0.0% | 4.44e-1 | 0.1 ms |
| 2 | 14 → 12 | 10 → 9 | 60 → 57 | 5.0% | 1.01e-1 | 0.2 ms |
| 4 | 28 → 22 | 20 → 17 | 120 → 111 | 7.5% | 2.44e-2 | 0.5 ms |
| 8 | 56 → 42 | 40 → 33 | 240 → 219 | 8.8% | 6.06e-3 | 0.9 ms |
| 16 | 112 → 82 | 80 → 65 | 480 → 435 | 9.4% | 1.51e-3 | 2.6 ms |
| 32 | 224 → 162 | 160 → 129 | 960 → 867 | 9.7% | 3.78e-4 | 6.0 ms |
| 64 | 448 → 322 | 320 → 257 | 1920 → 1731 | 9.8% | 9.45e-5 | 19.5 ms |

Gate counts fall by up to 28% (448 → 322); the weighted cost falls by less,
because CX, which dominate it, are unchanged. Runtimes are from one run and vary
between machines.

**Main finding.** After optimization a second-order circuit costs almost the
same as a first-order one (`5n + 2` vs `5n` gates, identical CX count) but is
far more accurate. At 64 steps, 322 gates give an error of 9.4e-5, against
1.5e-2 for 320 first-order gates. The second-order circuit with 4 steps
(22 gates, error 2.4e-2) beats the first-order circuit with 32 steps (160 gates,
error 3.1e-2). See `compiler_error_vs_gates.png`.

Degenerate parameters are genuine opportunities and are covered by tests: with
`J = 0` an 8-step first-order circuit collapses to 2 RX gates, and with `h = 0`
to CX–RZ–CX.

### Stage 3: thermodynamics

J = 1, T from 0.01 to 100 (81 log-spaced points), h/J = 0.25, 0.5, 1, 2.

| h/J | T | U | S | C | m_x | <Z1Z2> |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.01 | -1.11803 | 0.00010 | 0.00104 | 0.44721 | 0.89443 |
| 0.25 | 1 | -0.83511 | 1.03236 | 0.43338 | 0.18878 | 0.74072 |
| 0.25 | 100 | -0.01125 | 1.38624 | 0.00011 | 0.00250 | 0.01000 |
| 0.5 | 0.01 | -1.41421 | 0.00000 | 0.00000 | 0.70711 | 0.70711 |
| 0.5 | 1 | -1.05120 | 0.95601 | 0.48031 | 0.36770 | 0.68350 |
| 0.5 | 100 | -0.01500 | 1.38622 | 0.00015 | 0.00500 | 0.01000 |
| 1 | 0.01 | -2.23607 | 0.00000 | 0.00000 | 0.89443 | 0.44721 |
| 1 | 1 | -1.83538 | 0.69430 | 0.64770 | 0.65924 | 0.51691 |
| 1 | 100 | -0.03000 | 1.38614 | 0.00030 | 0.01000 | 0.01000 |
| 2 | 0.01 | -4.12311 | 0.00000 | 0.00000 | 0.97014 | 0.24254 |
| 2 | 1 | -3.96108 | 0.21104 | 0.54844 | 0.92349 | 0.26711 |
| 2 | 100 | -0.08998 | 1.38584 | 0.00090 | 0.02000 | 0.01000 |

- **Limits.** As T -> 0, U tends to the ground energy `-sqrt(J^2 + 4h^2)` and S
  to 0. As T -> infinity, S tends to ln 4 = 1.38629 and U, C, m_x and <Z1Z2> to
  0. `|m_z| <= 2.7e-15` everywhere.
- **Small h/J.** At h/J = 0.25 the residual entropy reaches 1.0e-4 at T = 0.01.
  The gap between the two lowest levels, `sqrt(J^2 + 4h^2) - J = 0.118`, is
  small, so S shows a plateau near ln 2 and C has two Schottky peaks. The low
  peak comes from the near-degenerate ferromagnetic doublet `{|00>, |11>}`,
  split by the field; the high peak comes from the gap of order J.
- **Large h/J.** A larger field aligns the spins with it: m_x grows and
  <Z1Z2> shrinks.

### Stage 3: quench, Trotter error vs compilation error

**Exact evolution, t in [0, 5].** It conserves the trace (drift 1.6e-15), the
entropy (3.2e-15) and `<H_f>` (2.2e-15). The state moves a trace distance of up
to 0.49 away from `rho(0)`, and `m_x` oscillates between about 0.23 and 0.92.

**Fixed time step (dt = 0.25, 1 to 20 steps, t up to 5):**

| Order | Max Trotter error (m_x, <Z1Z2>, <H_f>) | Max compilation error |
|---|---|---|
| 1st | 0.059, 0.166, 0.163 | exactly 0 (the optimizer leaves the circuit unchanged) |
| 2nd | 0.039, 0.023, 0.022 | 1.4e-15 |

**Fixed time (t = 1), the circuits of the compiler benchmark.** The table gives
the maximum over m_x, m_z, <Z1Z2> and <H_f>:

| Steps | 1st-order Trotter error | 2nd-order Trotter error | 2nd-order compilation error |
|---:|---:|---:|---:|
| 1 | 8.7e-1 | 5.2e-1 | 0 |
| 2 | 2.0e-1 | 1.1e-1 | 8.9e-16 |
| 4 | 4.7e-2 | 2.7e-2 | 1.4e-15 |
| 8 | 1.6e-2 | 6.7e-3 | 3.1e-15 |
| 16 | 1.0e-2 | 1.7e-3 | 7.1e-15 |
| 32 | 5.7e-3 | 4.2e-4 | 1.1e-14 |
| 64 | 3.0e-3 | 1.0e-4 | 4.2e-15 |

All 270 compiled observables agree with their original circuits within the
bound. The largest compilation error is 1.1e-14, which is six orders of
magnitude below the 2e-8 bound and at least ten orders below the Trotter error
of the same circuit. The trace distance between the original and optimized
states is at most 4.5e-15. Compilation therefore does not change the physics;
all the deviation from the exact dynamics is Trotter error, which compilation
neither adds nor removes.

The Trotter circuits are unitary, so they conserve trace and entropy exactly
(error at most 1.9e-14). They do **not** conserve `<H_f>`: the Trotter step is
the exact evolution of a slightly different Hamiltonian. The energy drift is a
direct physical signature of the Trotter error, about 7 times smaller at second
order (0.022 against 0.163 at dt = 0.25).

## Limitations

- **Local rules only.** The optimizer never re-synthesizes. Any two-qubit
  unitary needs at most 3 CX, while the circuits here use `2n`; local exact
  rules cannot approach that bound.
- **Sufficient commutation criterion.** It misses some commuting pairs
  (anything involving H, for example) and does not move gates to expose new
  opportunities (no commutation-based reordering or rewriting to a different
  gate set).
- **Greedy, first-found search.** Rewrites are accepted only if they lower the
  cost; there is no exploration of cost-neutral or cost-increasing paths, which
  Quartz uses to escape local minima.
- **Small gate set**, bound parameters only, no measurements.
- **Dense verification** scales as 4^qubits and is meant for small circuits.
  Equivalence is checked per circuit for concrete angles; it is not a proof for
  all parameter values (the rules themselves are exact by construction).
- **Cost weights** are a convention, not a hardware model.
- **Small systems.** Stages 1 to 3 study two spins; the chain experiments reach
  12 spins with one model (transverse-field Ising). There is no finite-size
  scaling of thermodynamic quantities, and a single quench protocol is studied.
- **Baselines are default-configuration runs** of Qiskit and tket with one seed;
  for two spins they resynthesize the whole circuit (2 CX), which this
  optimizer does not.
- **Ideal unitary circuits.** Observables are computed from the density matrix,
  not from sampled measurements, so there is no shot noise or hardware noise.
  Preparing the thermal state on a quantum computer is not addressed.

## Next steps

1. Automatic discovery of small circuit identities by enumeration (Quartz-style),
   checked with `are_equivalent`.
2. Search beyond greedy descent (e.g. accepting cost-neutral rewrites, or a
   bounded best-first search).
3. Other Hamiltonians (a longitudinal field, longer-range couplings).
4. Estimating observables from measurement samples, with shot noise.
