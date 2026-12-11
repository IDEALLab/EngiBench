"""Core API for Problem and other base classes."""

from collections.abc import Sequence
import dataclasses
from enum import auto
from enum import Enum
from typing import Any, Generic, TypeVar

from datasets import Dataset
from datasets import load_dataset
from gymnasium import spaces
import numpy as np
import numpy.typing as npt

from engibench import constraint

DesignType = TypeVar("DesignType")


@dataclasses.dataclass
class OptiStep:
    """Optimization step."""

    obj_values: npt.NDArray
    step: int

    # Additional Gradient Fields
    x: npt.NDArray | None = None
    """the current design before the gradient update"""
    x_sensitivities: npt.NDArray | None = None
    """the sensitivities of the design variables"""
    x_update: npt.NDArray | None = None
    """the gradient update step taken by the optimizer"""
    obj_values_update: npt.NDArray | None = None
    """how the objective values change after the update step"""


class ObjectiveDirection(Enum):
    """Direction of the objective function."""

    MINIMIZE = auto()
    MAXIMIZE = auto()


@dataclasses.dataclass
class SimulationResult:
    """Base type for the return value of `Problem.simulate_with_details()`.

    Derived problem classes may return instances of derived `SimulationResult` classes, to return more fields.
    """

    objective_values: npt.NDArray
    """Performance of the simulated design -- each entry corresponds to an objective value."""


class Problem(Generic[DesignType]):
    r"""Main class for defining an engineering design problem.

    This class assumes there is:

    - an underlying simulator that is called to evaluate the performance of a design (see `simulate` method);
    - a dataset containing representations of designs and their performances (see `design_space`, `dataset_id` attributes);

    The main API methods that users should use are:

    - :meth:`check_constraints` - to check if a design and conditions violate any constraints.
    - :meth:`simulate` - to simulate a design and return the performance given some conditions.
    - :meth:`simulate_verbose` - to simulate a design and return the performance and problem specific additional data given some conditions.
    - :meth:`optimize` - to optimize a design starting from a given point, e.g., using adjoint solver included inside the simulator.
    - :meth:`reset` - to reset the simulator and numpy random to a given seed. Should be called before each call to `simulate` or `optimize`.
    - :meth:`render` - to render a design in a human-readable format.
    - :meth:`random_design` - to generate a valid random design.

    There are some attributes that help understanding the problem:

    - :attr:`objectives` - a dictionary with the names of the objectives and their types (minimize or maximize).
    - :attr:`conditions` - the conditions for the design problem.
    - :attr:`design_space` - the space of designs (outputs of algorithms).
    - :attr:`dataset_id` - a string identifier for the problem -- useful to pull datasets.
    - :attr:`dataset` - the dataset with designs and performances.
    - :attr:`container_id` - a string identifier for the singularity container.

    Having all these defined in the code allows to easily extract the columns we want from the dataset to train ML models.

    Note:
        This class is generic and should be subclassed to define the specific problem.

    Note:
        This class is parameterized with `DesignType` is the type of the design that is optimized (e.g. a Numpy array representing the design).

    Note:
        Some simulators also ask for simulator related configurations. These configurations are generally defined in the
        problem implementation, do not appear in the `problem.conditions`, but sometimes appear in the dataset (for
        advanced usage). You can override them by using the `config` argument in the `simulate` or `optimize` method.
    """

    # Must be defined in subclasses
    version: int
    """Version of the problem"""
    objectives: tuple[tuple[str, ObjectiveDirection], ...]
    """Objective names and types (minimize or maximize)"""
    Conditions: type
    """Conditions for the design problem as a dataclass declaring types, defaults and constraints"""
    conditions: Any
    """Conditions for the design problem"""
    design_space: spaces.Space[DesignType]
    """Design space (algorithm output)"""
    Config: type
    """Dataclass declaring types, defaults (optional) and constraints"""
    config: Any | None = None
    """Instance of :class:`Config` held by an instance of `Problem`"""
    dataset_id: str
    """String identifier for the problem (useful to pull datasets)"""
    design_constraints: tuple[constraint.Constraint, ...] = ()
    """Additional constraints for designs"""
    _dataset: Dataset | None = None
    """Dataset with designs and performances"""
    container_id: str | None
    """String identifier for the singularity container"""

    # This handles the RNG properly
    np_random: np.random.Generator

    def __init__(self, seed: int = 0) -> None:
        """Initialize the problem."""
        self.reset(seed=seed)

    @property
    def dataset(self) -> Dataset:
        """Pulls the dataset if it is not already loaded."""
        if self._dataset is None:
            self._dataset = load_dataset(self.dataset_id)
        return self._dataset

    @property
    def objectives_keys(self) -> list[str]:
        """Returns the objective names as a list."""
        return [name for name, _ in self.objectives]

    @property
    def conditions_keys(self) -> list[str]:
        """Returns the condition names as a list."""
        return [f.name for f in dataclasses.fields(self.conditions)]

    def simulate_verbose(self, design: DesignType, config: dict[str, Any] | None = None) -> SimulationResult:
        r"""Launch a simulation on the given design and return the performance.

        Similar to :py:meth:`Problem.simulate()` but usually returns more values, which can lead to
        an increase of computational intensity when compared to :py:meth:`Problem.simulate()`.

        Implementations returning more than just the objective values should return an instance of a
        class which is derived from :class:`SimulationResult` and document the additional fields.

        Args:
            design (DesignType): The design to simulate.
            config (dict): A dictionary with configuration (e.g., boundary conditions, filenames) for the optimization.
            **kwargs: Additional keyword arguments.

        Returns:
            An instance of `SimulationResult` or a derived class.
        """
        raise NotImplementedError

    def simulate(self, design: DesignType, config: dict[str, Any] | None = None) -> npt.NDArray:
        r"""Launch a simulation on the given design and return the performance.

        The default implementation just calls :py:meth:`Problem.simulate_verbose()` and only returns the objective values.
        If the problem allows to determine the objective values in a simpler, less computationally intensive way than
        :py:meth:`Problem.simulate_verbose()`, the default implementation should be overloaded by a custom implementation.

        Args:
            design (DesignType): The design to simulate.
            config (dict): A dictionary with configuration (e.g., boundary conditions, filenames) for the optimization.
            **kwargs: Additional keyword arguments.

        Returns:
            np.array: The performance of the design -- each entry corresponds to an objective value.
        """
        return self.simulate_verbose(design, config).objective_values

    def optimize(
        self, starting_point: DesignType, config: dict[str, Any] | None = None
    ) -> tuple[DesignType, Sequence[OptiStep]]:
        r"""Some simulators have built-in optimization. This function optimizes the design starting from `starting_point`.

        This is optional and will probably be implemented only for some problems.

        A problem may let `starting_point` default to `None`. It then starts from its own default
        design, described in that problem's documentation.

        Args:
            starting_point (DesignType): The starting point for the optimization. Some problems also accept `None`.
            config (dict): A dictionary with configuration (e.g., boundary conditions, filenames) for the optimization.

        Returns:
            Tuple[DesignType, list[OptiStep]]: The optimized design and the optimization history.
        """
        raise NotImplementedError

    def reset(self, seed: int | None = None) -> None:
        r"""Reset the simulator and numpy random to a given seed.

        Args:
            seed (int, optional): The seed to reset to. If None, a random seed is used.
        """
        self.seed = seed
        self.np_random = np.random.default_rng(seed)

    def render(self, design: DesignType, *, open_window: bool = False) -> Any:
        r"""Render the design in a human-readable format.

        Args:
            design (DesignType): The design to render.
            open_window (bool): Whether to open a window to display the design.

        Returns:
            Any: The rendered design.
        """
        raise NotImplementedError

    def random_design(self) -> tuple[DesignType, int]:
        r"""Generate a random design.

        Returns:
            DesignType: The random design.
            idx: The index of the design in the dataset.
        """
        raise NotImplementedError

    def check_constraints(self, design: DesignType, config: dict[str, Any]) -> constraint.Violations:
        """Check if config and design violate any constraints declared in `Config` and `design_space`.

        Return a :class:`constraint.Violations` object containing all violations.

        If the class instance holds an attribute `config` which is not `None`,
        the fields of `config` will be used as default values.
        """
        checked_config = self.Config(**config) if self.config is None else dataclasses.replace(self.config, **config)
        effective_config = dataclasses.asdict(checked_config)
        violations = constraint.check_field_constraints(checked_config)

        @constraint.constraint
        def design_constraint(design: DesignType) -> None:
            assert self.design_space.contains(design), "design ∉ design_space"

        violations.n_constraints += 1 + len(self.design_constraints)
        for c in (design_constraint, *self.design_constraints):
            design_violation = c.check_dict({"design": design, **effective_config})
            if design_violation is not None:
                violations.violations.append(design_violation)

        return violations
