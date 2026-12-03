# HeatConduction3D

``` {problem:table}
:lead: Milad Habibi @MIladHB
```

## Motivation
Heat conduction problems serve as fundamental benchmarks for the development and evaluation of design optimization methods, with applications ranging from thermal management in electronic devices to insulation systems and
heat exchangers in industrial applications. As thermal management has become critical in fields such as aerospace, automotive, and consumer electronics,  both industry and academia have shown growing interest in advanced thermal
design systems. In response to this demand, topology optimization has become popular as a powerful approach for improving heat dissipation while minimizing material usage.  In addition, the development of additive manufacturing
technologies has made the complex geometries produced by topology optimization more feasible to fabricate in real-world applications.

## Design space
These problems are a specific subset of topology optimization problems aimed at minimizing thermal compliance within a unit cube (3D), subject to: a constraint on the volume of highly conductive material used, and given boundary conditions,
particularly the location of the adiabatic region. The adiabatic region refers to a  prescribed symmetric area on the bottom surface of the 3D problem space. The 3D design space is represented as a 3D tensor of densities. By default,
a $51 \times 51 \times 51$ space is used for the 3D problem.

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
The dataset has been generated the dolfin-adjoint software. It is hosted on the [Hugging Face Datasets Hub](https://huggingface.co/datasets/IDEALLab/heat_conduction_3d_v1).

### v0

#### Fields
The dataset only contains conditions and optimal designs (no objective).

#### Creation Method
The creation method for the dataset is specified in the reference paper.

## Citation
This problem and its dataset were introduced in the paper below. If you use them in your research, please cite it, together with the [EngiBench paper](https://github.com/IDEALLab/EngiBench#citing):

```bibtex
@article{habibi2025mse,
  author  = {Habibi, Milad and Bernard, Shai and Wang, Jun and Fuge, Mark},
  title   = {Mean Squared Error May Lead You Astray When Optimizing Your Inverse Design Methods},
  journal = {Journal of Mechanical Design},
  volume  = {147},
  number  = {2},
  pages   = {021701},
  year    = {2025},
  doi     = {10.1115/1.4066102}
}
```

The problem is the 3D extension of example 1 of Gersborg-Hansen et al. (2006), based on the dolfin-adjoint Poisson topology optimization example. The material interpolation follows the SIMP approach (Bendsøe and Sigmund, 2003), and the optimization is solved with IPOPT (Wächter and Biegler, 2006):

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

