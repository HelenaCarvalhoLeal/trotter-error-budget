"""Chain circuits, sparse chain physics, state-vector equivalence and the structural prediction."""

import numpy as np
import pytest
from scipy.linalg import expm

from experiments.chain_scaling import predicted_gates_after
from src.circuits.chain import chain_bonds, chain_trotter_circuit
from src.circuits.trotter import second_order_trotter_circuit, trotter_circuit
from src.compiler import optimize
from src.physics.chain import chain_hamiltonian, exact_state, zero_state
from src.verification.equivalence import circuit_to_unitary
from src.verification.statevector import random_state_agreement


def test_two_spin_chain_equals_existing_builders():
    assert np.allclose(circuit_to_unitary(chain_trotter_circuit(2, 1, .5, .7, 3, 1)),
                       circuit_to_unitary(trotter_circuit(1, .5, .7, 3)))
    assert np.allclose(circuit_to_unitary(chain_trotter_circuit(2, 1, .5, .7, 3, 2)),
                       circuit_to_unitary(second_order_trotter_circuit(1, .5, .7, 3)))


def test_bonds():
    assert chain_bonds(4) == [(0, 1), (1, 2), (2, 3)]
    assert chain_bonds(4, periodic=True) == [(0, 1), (1, 2), (2, 3), (3, 0)]
    assert chain_bonds(5, bond_order="even_odd") == [(0, 1), (2, 3), (1, 2), (3, 4)]


@pytest.mark.parametrize("args", [(1,), (2, True), (4, False, "zigzag")])
def test_invalid_chain_arguments(args):
    with pytest.raises(ValueError):
        chain_bonds(*args)


@pytest.mark.parametrize("periodic", [False, True])
def test_trotter_converges_to_dense_exponential(periodic):
    exact = expm(-1j * 0.7 * chain_hamiltonian(4, 1.0, 0.5, periodic).toarray())
    approx = circuit_to_unitary(chain_trotter_circuit(4, 1.0, 0.5, 0.7, 256, 2, periodic))
    assert np.linalg.norm(exact - approx, 2) < 1e-4


def test_sparse_krylov_matches_dense_expm():
    h = chain_hamiltonian(5, 1.0, 0.5, True)
    psi = zero_state(5)
    assert np.allclose(exact_state(psi, h, 1.3), expm(-1j * 1.3 * h.toarray()) @ psi)


def test_bond_order_does_not_change_the_operator():
    a = chain_trotter_circuit(5, 1, .5, 1, 3, 2, True, "sequential")
    b = chain_trotter_circuit(5, 1, .5, 1, 3, 2, True, "even_odd")
    assert np.allclose(circuit_to_unitary(a), circuit_to_unitary(b))


def test_random_state_agreement_detects_difference():
    a = chain_trotter_circuit(3, 1, .5, 1, 2, 1)
    b = chain_trotter_circuit(3, 1, .6, 1, 2, 1)
    assert random_state_agreement(a, a) < 1e-12
    assert random_state_agreement(a, b) > 1e-2


@pytest.mark.parametrize("n_spins,periodic,order,steps", [(3, False, 1, 4), (3, True, 2, 4), (5, False, 2, 3),
                                                          (6, True, 1, 2), (4, True, 2, 1)])
def test_gate_count_prediction_and_equivalence(n_spins, periodic, order, steps):
    circuit = chain_trotter_circuit(n_spins, 1, .5, 1, steps, order, periodic)
    result = optimize(circuit, verify=True)
    assert result.optimized_cost.gates == predicted_gates_after(n_spins, periodic, order, steps)
    assert result.optimized_cost.two_qubit_gates == result.original_cost.two_qubit_gates
    assert result.verification.equivalent
    assert random_state_agreement(result.original, result.optimized) < 1e-8
