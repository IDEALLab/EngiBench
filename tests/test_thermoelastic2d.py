import dataclasses

import pytest

from engibench.problems.thermoelastic2d import ThermoElastic2D
from engibench.problems.thermoelastic2d.model.fea_model import FeaModel


class FilterWasBuiltError(Exception):
    """Raised by the recording filter to stop the solver before any physics runs."""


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


RADIUS_THE_DATASET_WAS_MADE_WITH = 1.1


def test_default_rmin_is_the_radius_the_dataset_was_made_with() -> None:
    assert ThermoElastic2D().conditions.rmin == RADIUS_THE_DATASET_WAS_MADE_WITH
