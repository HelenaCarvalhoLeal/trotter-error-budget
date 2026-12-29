import math

import numpy as np
import pytest

from src.circuits.chain import chain_trotter_circuit
from src.circuits.synthetic import random_circuit
from src.compiler.approximate import quantize_rotations, rotation_count, rotation_error_bound
from src.verification.equivalence import circuit_to_unitary


def op_error(a, b):
    ua, ub = circuit_to_unitary(a), circuit_to_unitary(b)
    return float(np.linalg.norm(ua - ub, 2))


@pytest.mark.parametrize("bits", [2, 4, 8, 12])
def test_error_is_within_the_analytic_bound(bits):
    for seed in range(5):
        circuit = random_circuit(3, 40, seed)
        approx = quantize_rotations(circuit, bits)
        assert op_error(circuit, approx) <= rotation_error_bound(circuit, bits) * (1 + 1e-9) + 1e-12


def test_angles_land_on_the_grid_and_other_gates_are_untouched():
    circuit = chain_trotter_circuit(3, 1.0, 0.5, 1.0, 4, 2)
    approx = quantize_rotations(circuit, 5)
    step = 2 * math.pi / 32
    for before, after in zip(circuit.data, approx.data):
        assert before.operation.name == after.operation.name
        if after.operation.name in ("rx", "rz"):
            k = float(after.operation.params[0]) / step
            assert k == pytest.approx(round(k), abs=1e-9)


def test_many_bits_recover_the_circuit():
    circuit = chain_trotter_circuit(3, 1.0, 0.5, 1.0, 4, 1)
    assert op_error(circuit, quantize_rotations(circuit, 40)) < 1e-8


def test_rotation_count_and_validation():
    circuit = chain_trotter_circuit(4, 1.0, 0.5, 1.0, 2, 2)
    assert rotation_count(circuit) == 2 * (3 + 2 * 4)
    with pytest.raises(ValueError):
        quantize_rotations(circuit, 0)


def test_experiment_budget_holds_on_a_small_grid(monkeypatch):
    from experiments import approximate_compilation as ac

    monkeypatch.setattr(ac, "SIZES", (2, 3))
    monkeypatch.setattr(ac, "STEPS", (2, 8))
    monkeypatch.setattr(ac, "BITS", (3, 6, 12))
    rows = ac.run()
    assert rows and ac.failures(rows) == []
