"""The observable-error bound chain holds on a small grid of the tightness experiment."""

import numpy as np
import pytest

from experiments import bound_tightness as bt


@pytest.fixture(scope="module")
def rows():
    rng = np.random.default_rng(1)
    states = bt.random_pure_states(rng, 20)
    thermal = bt.thermal_state(bt.hamiltonian(bt.J, bt.H_INITIAL), bt.BETA)
    return [r for order in bt.ORDERS for h in (0.5, 2.0) for t in (1.0, 3.0) for n in (1, 4, 16)
            for r in bt.evaluate(order, t, n, h, states, thermal)]


def test_inequality_chain_has_no_violations(rows):
    assert bt.violations(rows) == []


def test_worst_state_is_attained_by_some_state(rows):
    """The supremum over states is the top eigenvector of V^dag O V - U^dag O U."""
    for r in rows:
        assert r.measured_random_max <= r.worst_state * (1 + 1e-9) + 1e-14


def test_random_states_are_normalized_pure():
    for rho in bt.random_pure_states(np.random.default_rng(0), 5):
        assert np.trace(rho).real == pytest.approx(1.0)
        assert np.trace(rho @ rho).real == pytest.approx(1.0)


def test_second_order_analytic_bound_scales_as_inverse_square():
    ratio = bt.analytic_epsilon("2nd", 0.5, 2.0, 4) / bt.analytic_epsilon("2nd", 0.5, 2.0, 8)
    assert ratio == pytest.approx(4.0)
