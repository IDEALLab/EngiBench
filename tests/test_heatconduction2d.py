"""Tests for the HeatConduction2D problem.

`optimize` records, for every step, the design it was evaluated at, the gradient
of the thermal compliance there, and the move the optimizer made from it. These
tests pin each field to the step it belongs to.

The solver runs in a container, so these tests need Linux. A coarse grid and few
iterations keep them fast.

The grid has 16 intervals on purpose. The solver scripts find the image cell of a
mesh vertex by dividing its coordinate by the spacing and cutting off the
fraction. With 16 intervals that division is exact. With 20 or 100 it is not, and
the scripts read some vertices from a neighboring cell, so `simulate()` would not
see exactly the design it is given and the finite-difference test could not hold.
"""

from itertools import pairwise
import sys

import numpy as np
import pytest

from engibench.problems.heatconduction2d.v0 import HeatConduction2D

RESOLUTION = 17
MAX_ITER = 4
VOLFRAC = 0.5

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the heat solver runs in a Linux container")


@pytest.fixture(scope="module")
def problem() -> HeatConduction2D:
    return HeatConduction2D(seed=0, resolution=RESOLUTION, volfrac=VOLFRAC)


@pytest.fixture(scope="module")
def optimized(problem: HeatConduction2D) -> tuple[np.ndarray, list]:
    """Run optimize once and reuse across tests (the expensive step)."""
    problem.reset(seed=0)
    return problem.optimize(config={"max_iter": MAX_ITER})


def test_history_is_numbered_from_zero(optimized: tuple) -> None:
    """The log has one line for the starting design and one per iteration."""
    _opt, history = optimized
    assert 1 <= len(history) <= MAX_ITER + 1
    assert [step.step for step in history] == list(range(len(history)))


def test_every_step_records_design_sensitivities_and_update(optimized: tuple) -> None:
    _opt, history = optimized
    for step in history:
        # `x` has the layout of the design optimize() returns.
        assert step.x.shape == (RESOLUTION, RESOLUTION)
        # One sensitivity and one move per design variable.
        assert step.x_sensitivities.shape == step.x.shape
        assert step.x_update.shape == step.x.shape
        assert np.all(np.isfinite(step.x_sensitivities))


def test_the_first_step_is_the_starting_design(problem: HeatConduction2D, optimized: tuple) -> None:
    _opt, history = optimized
    np.testing.assert_allclose(history[0].x, problem.initialize_design(VOLFRAC, RESOLUTION), atol=1e-12)


def test_the_last_step_moves_to_the_returned_design(optimized: tuple) -> None:
    """A step has the returned design's layout, so the two compare element by element."""
    returned, history = optimized
    assert returned.shape == history[-1].x.shape
    np.testing.assert_allclose(history[-1].x + history[-1].x_update, returned, atol=1e-12)


def test_sensitivities_match_a_finite_difference_of_simulate(problem: HeatConduction2D, optimized: tuple) -> None:
    """The recorded sensitivities are the gradient of simulate() at the recorded design.

    Nudge the design a small distance along a random direction, both ways, and
    simulate each. The change in compliance per unit distance must match the
    recorded sensitivities projected onto that direction. The first and last
    steps are enough, and each check costs two solves.
    """
    _opt, history = optimized
    random_direction = np.random.default_rng(0).standard_normal((RESOLUTION, RESOLUTION))
    nudge = 1e-3
    for step in (history[0], history[-1]):
        # Nudge only the variables away from their bounds, so both nudged designs stay inside the design space.
        away_from_bounds = (step.x > 10 * nudge) & (step.x < 1 - 10 * nudge)
        direction = random_direction * away_from_bounds
        assert away_from_bounds.any()
        problem.reset(seed=0)
        compliance_ahead = problem.simulate(step.x + nudge * direction)
        problem.reset(seed=0)
        compliance_behind = problem.simulate(step.x - nudge * direction)
        measured_slope = (compliance_ahead - compliance_behind) / (2 * nudge)
        recorded_slope = np.sum(step.x_sensitivities * direction)
        # A slope along a random direction is a sum of terms of both signs, so it can
        # be much smaller than the gradient itself. The error is therefore measured
        # against the steepest slope this direction could have had.
        steepest_possible_slope = np.linalg.norm(step.x_sensitivities) * np.linalg.norm(direction)
        np.testing.assert_allclose(measured_slope, recorded_slope, rtol=0, atol=1e-3 * steepest_possible_slope)


def test_update_is_the_move_to_the_next_design(optimized: tuple) -> None:
    """x_update is the step the optimizer took, so it lands on the next design."""
    _opt, history = optimized
    for step, following in pairwise(history):
        np.testing.assert_allclose(step.x + step.x_update, following.x, atol=1e-12)


def test_objective_delta_is_filled_in_except_on_the_last_step(optimized: tuple) -> None:
    """A step's delta needs the next step's objective, so the last one has none."""
    _opt, history = optimized
    if len(history) < 2:  # noqa: PLR2004 - a single step has no delta to check
        pytest.skip("optimization converged in one step")
    for step, following in pairwise(history):
        np.testing.assert_allclose(step.obj_values_update, following.obj_values - step.obj_values)
    assert history[-1].obj_values_update is None
