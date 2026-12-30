"""Tests for the ThermoElastic2D problem.

The solver builds its sensitivity filter with the `rmin` condition, and the default
`rmin` is the radius the dataset was made with.

`optimize` may be called without a starting design. It then starts from uniform
material: every element set to the requested volume fraction. A few iterations
keep the tests fast.
"""

import dataclasses

import numpy as np
import pytest

from engibench.problems.thermoelastic2d import ThermoElastic2D
from engibench.problems.thermoelastic2d.model.fea_model import FeaModel

MAX_ITER = 3
VOLFRAC = 0.4
TOL = 1e-9
RADIUS_THE_DATASET_WAS_MADE_WITH = 1.1


class FilterWasBuiltError(Exception):
    """Raised by the recording filter to stop the solver before any physics runs."""


@pytest.fixture(scope="module")
def problem() -> ThermoElastic2D:
    return ThermoElastic2D(seed=0)


@pytest.mark.parametrize("rmin", [1.1, 1.5, 2.0])
def test_solver_builds_its_filter_with_the_rmin_condition(monkeypatch: pytest.MonkeyPatch, rmin: float) -> None:
    radius_the_solver_used = []

    def record_the_radius(_self: FeaModel, _nelx: int, _nely: int, rmin: float) -> None:
        radius_the_solver_used.append(rmin)
        raise FilterWasBuiltError

    monkeypatch.setattr(FeaModel, "get_filter", record_the_radius)
    conditions = dataclasses.asdict(ThermoElastic2D().conditions)
    conditions["rmin"] = rmin

    with pytest.raises(FilterWasBuiltError):
        FeaModel().run(conditions)

    assert radius_the_solver_used == [rmin]


def test_default_rmin_is_the_radius_the_dataset_was_made_with() -> None:
    assert ThermoElastic2D().conditions.rmin == RADIUS_THE_DATASET_WAS_MADE_WITH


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
