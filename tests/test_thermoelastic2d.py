"""Tests for the ThermoElastic2D problem.

`optimize` may be called without a starting design. It then starts from uniform
material: every element set to the requested volume fraction. A few iterations
keep the tests fast.
"""

import numpy as np
import pytest

from engibench.problems.thermoelastic2d import ThermoElastic2D

MAX_ITER = 3
VOLFRAC = 0.4
TOL = 1e-9


@pytest.fixture(scope="module")
def problem() -> ThermoElastic2D:
    return ThermoElastic2D(seed=0)


def test_optimize_without_a_start_begins_at_uniform_material(problem: ThermoElastic2D) -> None:
    """No starting design and an explicit uniform one at the volume fraction give the same run."""
    config = {"max_iter": MAX_ITER, "volfrac": VOLFRAC}
    uniform_at_the_volume_fraction = VOLFRAC * np.ones(problem.design_space.shape)

    design, history = problem.optimize(config=config)
    expected_design, expected_history = problem.optimize(uniform_at_the_volume_fraction, config=config)

    np.testing.assert_allclose(design, expected_design, rtol=0, atol=TOL)
    for step, expected_step in zip(history, expected_history, strict=True):
        np.testing.assert_allclose(step.obj_values, expected_step.obj_values, rtol=TOL)


def test_optimize_accepts_conditions_stored_as_lists(problem: ThermoElastic2D) -> None:
    """A dataset row stores the element masks as nested lists, and can be passed in as it is."""
    as_arrays = {"max_iter": MAX_ITER, "volfrac": VOLFRAC, "fixed_elements": problem.conditions.fixed_elements}
    as_lists = {**as_arrays, "fixed_elements": problem.conditions.fixed_elements.tolist()}

    design, _history = problem.optimize(config=as_lists)
    expected_design, _expected_history = problem.optimize(config=as_arrays)

    np.testing.assert_allclose(design, expected_design, rtol=0, atol=TOL)
