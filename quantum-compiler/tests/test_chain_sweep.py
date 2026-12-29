"""Minimal-grid check of the parameter sweep."""

from experiments import chain_sweep as cs


def test_minimal_sweep_has_no_failures():
    rows = cs.run(sizes=(3,), h_grid=(0.25, 2.0), t_grid=(0.5, 2.0), steps_grid=(1, 4))
    assert rows and cs.failures(rows) == []


def test_epsilon_decreases_with_steps():
    norms = {"AF": 4.0, "AAF": 8.0, "FFA": 8.0}
    for order in (1, 2):
        assert cs.analytic_epsilon(order, norms, 0.5, 1.0, 8) < cs.analytic_epsilon(order, norms, 0.5, 1.0, 4)
