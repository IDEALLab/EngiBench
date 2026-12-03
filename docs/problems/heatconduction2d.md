# HeatConduction2D

``` {problem:table}
:lead: Milad Habibi @MIladHB
```

## Design space
These problems are a specific subset of topology optimization problems aimed at minimizing thermal compliance within a unit square (2D) subject to: a constraint on the volume of highly conductive material used, and given boundary conditions,
particularly the location of the adiabatic region. The adiabatic region refers to a symmetric length on the bottom side of the 2D problem space . The design space for the 2D problem consists of a 2D array representing solid densities,
which is parametrized by resolution, that is, 'DesignSpace = [0,1] By default, a $101 \times 101$ space is used for the 2D problem.

## Objectives
The objective is defined and indexed as follows:

0. `c`: Thermal compliance coefficient to minimize.

## Conditions
The conditions are defined by the following parameters:

```{problem:conditions}
```

## Simulator
The simulator is a docker container with the dolfin-adjoint software that computes the thermal compliance of the design.
We convert use intermediary files to convert from and to the simulator that is run from a Docker image.

## Dataset
The dataset has been generated the dolfin-adjoint software. It is hosted on the [Hugging Face Datasets Hub](https://huggingface.co/datasets/IDEALLab/heat_conduction_2d_v1).

### v0

#### Fields
The dataset only contains conditions and optimal designs (no objective).

#### Creation Method
The creation method for the dataset is specified in the reference paper.

## Citation
This problem and its dataset were introduced in the paper below. If you use them in your research, please cite it, together with the [EngiBench paper](https://github.com/IDEALLab/EngiBench#citing):

```bibtex
@article{habibi2026worth,
  author  = {Habibi, Milad and Wang, Jun and Fuge, Mark},
  title   = {When Is It Actually Worth Learning Inverse Design?},
  journal = {Journal of Mechanical Design},
  volume  = {148},
  number  = {6},
  pages   = {061704},
  year    = {2026},
  doi     = {10.1115/1.4070621}
}
```

An earlier version of this work appeared at IDETC 2023 ([doi:10.1115/DETC2023-116678](https://doi.org/10.1115/DETC2023-116678)).

The problem setup is example 1 of Gersborg-Hansen et al. (2006), as implemented in the dolfin-adjoint Poisson topology optimization example. The material interpolation follows the SIMP approach (Bendsøe and Sigmund, 2003), and the optimization is solved with IPOPT (Wächter and Biegler, 2006):

```bibtex
@article{gersborghansen2006heat,
  author  = {Gersborg-Hansen, Allan and Bends{\o}e, Martin P. and Sigmund, Ole},
  title   = {Topology optimization of heat conduction problems using the finite volume method},
  journal = {Structural and Multidisciplinary Optimization},
  volume  = {31},
  number  = {4},
  pages   = {251--259},
  year    = {2006},
  doi     = {10.1007/s00158-005-0584-3}
}

@book{bendsoe2003topology,
  author    = {Bends{\o}e, Martin P. and Sigmund, Ole},
  title     = {Topology Optimization: Theory, Methods, and Applications},
  publisher = {Springer},
  address   = {Berlin, Heidelberg},
  year      = {2003},
  doi       = {10.1007/978-3-662-05086-6}
}

@article{wachter2006ipopt,
  author  = {W{\"a}chter, Andreas and Biegler, Lorenz T.},
  title   = {On the implementation of an interior-point filter line-search algorithm for large-scale nonlinear programming},
  journal = {Mathematical Programming},
  volume  = {106},
  number  = {1},
  pages   = {25--57},
  year    = {2006},
  doi     = {10.1007/s10107-004-0559-y}
}
```

The simulator is built on dolfin-adjoint:

```bibtex
@article{mitusch2019dolfin,
  author  = {Mitusch, Sebastian K. and Funke, Simon W. and Dokken, J{\o}rgen S.},
  title   = {dolfin-adjoint 2018.1: automated adjoints for {FEniCS} and {Firedrake}},
  journal = {Journal of Open Source Software},
  volume  = {4},
  number  = {38},
  pages   = {1292},
  year    = {2019},
  doi     = {10.21105/joss.01292}
}
```

