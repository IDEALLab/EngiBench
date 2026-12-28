"""The 2D heat optimizer must run until the design has converged.

The solver has a strict stopping test and a looser one. The looser test ends a run
once 15 steps in a row look good enough. Its threshold used to be 1e-3, which is
larger than anything this problem produces, so every run ended after 17 solver
calls with an unfinished design.

The dataset was made with the looser test switched off. With it off, one run from
the default start gives back the design stored in the dataset. The test below
checks exactly that on one test row, which needs about 50 solver calls.

The solver runs in a container, so this test needs Linux.
"""

import sys

import numpy as np
import pytest

from engibench.problems.heatconduction2d.v0 import HeatConduction2D

DATASET_ROW = 12
CALLS_WHERE_EVERY_RUN_USED_TO_STOP = 17
# An unfinished run differs from the stored design by about 0.2. A finished one matches to rounding.
LARGEST_MEAN_PIXEL_DIFFERENCE_THAT_COUNTS_AS_THE_SAME_DESIGN = 1e-3

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the heat solver runs in a Linux container")


def test_one_run_gives_back_the_stored_dataset_design() -> None:
    problem = HeatConduction2D(seed=0)
    row = problem.dataset["test"][DATASET_ROW]
    stored_design = np.asarray(row["optimal_design"], dtype=float)

    design, history = problem.optimize(config={"volfrac": row["volfrac"], "length": row["length"]})

    assert len(history) > CALLS_WHERE_EVERY_RUN_USED_TO_STOP
    assert np.abs(design - stored_design).mean() < LARGEST_MEAN_PIXEL_DIFFERENCE_THAT_COUNTS_AS_THE_SAME_DESIGN
