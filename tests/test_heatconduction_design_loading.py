"""The heat solvers must read every pixel of the design they are given.

The solver scripts find the pixel of a mesh vertex by dividing its coordinate by
the grid spacing. That division can land just under a whole number. With 10
intervals, 3 * (1 / 10) / (1 / 10) is 2.9999999999999996. Cutting off the fraction
gives 2, so the vertex at position 3 would read pixel 2 and pixel 3 would never
be read at all. Rounding gives 3.

The test changes exactly the pixels at position 3 and checks that the simulated
objective moves. If the solver skipped those pixels, the two results would be
identical.

The solvers run in a container, so these tests need Linux. A grid of 10 intervals
keeps them fast and is one of the grids where the division is inexact.
"""

import sys

import numpy as np
import pytest

from engibench.problems.heatconduction2d.v0 import HeatConduction2D
from engibench.problems.heatconduction3d.v0 import HeatConduction3D

RESOLUTION = 11
POSITION_WHOSE_DIVISION_IS_INEXACT = 3
VOLFRAC = 0.5

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the heat solvers run in a Linux container")


def test_the_division_is_inexact_at_the_tested_position() -> None:
    """Guards the test itself: on this grid, cutting off the fraction picks the wrong pixel."""
    intervals = RESOLUTION - 1
    coordinate = POSITION_WHOSE_DIVISION_IS_INEXACT * 1.0 / intervals
    spacing = 1.0 / intervals

    assert int(coordinate / spacing) == POSITION_WHOSE_DIVISION_IS_INEXACT - 1
    assert int(np.rint(coordinate / spacing)) == POSITION_WHOSE_DIVISION_IS_INEXACT


@pytest.mark.parametrize("axis", [0, 1])
def test_simulate_2d_reads_every_pixel(axis: int) -> None:
    problem = HeatConduction2D(seed=0, resolution=RESOLUTION, volfrac=VOLFRAC)
    uniform = np.full((RESOLUTION, RESOLUTION), VOLFRAC)
    changed = uniform.copy()
    np.moveaxis(changed, axis, 0)[POSITION_WHOSE_DIVISION_IS_INEXACT] = 0.9

    objective = problem.simulate(uniform)[0]
    objective_after_the_change = problem.simulate(changed)[0]

    assert objective_after_the_change != pytest.approx(objective, rel=1e-6)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_simulate_3d_reads_every_voxel(axis: int) -> None:
    problem = HeatConduction3D(seed=0, resolution=RESOLUTION, volfrac=VOLFRAC)
    uniform = np.full((RESOLUTION, RESOLUTION, RESOLUTION), VOLFRAC)
    changed = uniform.copy()
    np.moveaxis(changed, axis, 0)[POSITION_WHOSE_DIVISION_IS_INEXACT] = 0.9

    objective = problem.simulate(uniform)[0]
    objective_after_the_change = problem.simulate(changed)[0]

    assert objective_after_the_change != pytest.approx(objective, rel=1e-6)
