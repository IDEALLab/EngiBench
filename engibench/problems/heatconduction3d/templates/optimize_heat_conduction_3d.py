#!/usr/bin/env python3

"""Topology optimization for heat conduction using the SIMP method with dolfin-adjoint.

The script reads initial design data, solves the heat conduction problem, and optimizes
material distribution to minimize thermal complaicen under a volume constraint.
"""

import glob
from importlib.util import find_spec
import os
import re

from fenics import dof_to_vertex_map
from fenics import dx
from fenics import File
from fenics import FunctionSpace
from fenics import grad
from fenics import inner
from fenics import MPI
from fenics import parameters
from fenics import SubDomain
from fenics import TestFunction
from fenics import XDMFFile
from fenics_adjoint import assemble
from fenics_adjoint import Constant
from fenics_adjoint import Control
from fenics_adjoint import DirichletBC
from fenics_adjoint import Function
from fenics_adjoint import InequalityConstraint
from fenics_adjoint import interpolate
from fenics_adjoint import IPOPTSolver
from fenics_adjoint import MinimizationProblem
from fenics_adjoint import ReducedFunctional
from fenics_adjoint import solve
from fenics_adjoint import UnitCubeMesh
import numpy as np
from pyadjoint.reduced_functional_numpy import set_local

from engibench.utils.cli import cast_argv
from engibench.utils.cli import np_array_from_stdin

# Ensure IPOPT is available
if find_spec("pyadjoint.ipopt") is None:
    raise ImportError("""This example depends on IPOPT and Python ipopt bindings. \
    When compiling IPOPT, make sure to link against HSL, as it \
    is a necessity for practical problems.""")


# Extract parameters
# NN: Grid size
# vol_f: Volume fraction
# width: Adiabatic boundary width
NN, vol_f, width, max_iter, output_path = cast_argv(int, float, float, int, str)
# Load Initial Design Data
image = np_array_from_stdin()

output_dir = os.path.dirname(output_path)

# Compute step size
step = 1.0 / float(NN)

# Generate x, y , and z coordinate values
x_values = np.linspace(0, 1, num=NN + 1)
y_values = np.linspace(0, 1, num=NN + 1)
z_values = np.linspace(0, 1, num=NN + 1)

# -------------------------------
# Mesh and Function Space Setup
# -------------------------------

# Create computational mesh
mesh = UnitCubeMesh(NN, NN, NN)

# Map image data to mesh vertices
x = mesh.coordinates().reshape((-1, 3))
h = 1.0 / NN
ii, jj, kk = np.array(x[:, 0] / h, dtype=int), np.array(x[:, 1] / h, dtype=int), np.array(x[:, 2] / h, dtype=int)

# Extract image values corresponding to mesh vertices
image_values = image[ii, jj, kk]

# Define function space
V = FunctionSpace(mesh, "CG", 1)
# Initialize function for initial guess
init_guess = Function(V)

# Map values to function space degrees of freedom
d2v = dof_to_vertex_map(V)
init_guess.vector()[:] = image_values[d2v].reshape(
    -1,
)
# -------------------------------
# Define Material Properties and Boundary Conditions
# -------------------------------
# Define parameters for optimization
p = Constant(5)  # Power in material model
eps = Constant(1e-3)  # Regularization parameter
alpha = Constant(1e-8)  # Functional regularization coefficient


def k(a):
    """Material property function based on design variable 'a'."""
    return eps + (1 - eps) * a**p


# Define function spaces for control and solution
A = FunctionSpace(mesh, "CG", 1)  # Control variable space
P = FunctionSpace(mesh, "CG", 1)  # Temperature solution space

# Define adiabatic boundary region
lb_2, ub_2 = 0.5 - width / 2, 0.5 + width / 2


class BoundaryConditions(SubDomain):
    """Defines Dirichlet boundary conditions on specific edges."""

    def inside(self, x, _on_boundary):
        """True if in the interior of the domain."""
        return (
            (x[2] > 0 and x[0] == 0)
            or (x[2] > 0 and x[0] == 1)
            or (x[2] > 0 and x[1] == 0)
            or (x[2] > 0 and x[1] == 1)
            or (x[2] == 1)
            or (x[2] == 0 and (x[0] < lb_2 or x[0] > ub_2) and (x[1] < lb_2 or x[1] > ub_2))
        )


# Apply boundary condition: Temperature = 0
T_bc = 0.0
bc = [DirichletBC(P, T_bc, BoundaryConditions())]

# Define heat source term
f = interpolate(Constant(1.0e-2), P)  # Default source term

# -------------------------------
# Forward Heat Conduction Simulation
# -------------------------------
parameters["form_compiler"]["optimize"] = True
parameters["form_compiler"]["cpp_optimize"] = True
parameters["form_compiler"]["cpp_optimize_flags"] = "-O3 -ffast-math -march=native"


def forward(a):
    """Solve the heat conduction PDE given a material distribution 'a'."""
    # ruff: noqa: N806
    T = Function(P, name="Temperature")
    v = TestFunction(P)

    # Define variational form
    F = inner(grad(v), k(a) * grad(T)) * dx - f * v * dx

    # Solve PDE
    solve(
        F == 0,
        T,
        bc,
        solver_parameters={
            "newton_solver": {
                "absolute_tolerance": 1.0e-7,
                "maximum_iterations": 20,
                "linear_solver": "cg",
                "preconditioner": "petsc_amg",
            }
        },
    )

    return T


# -------------------------------
# Optimization Process
# -------------------------------

# Initialize control variable
a = interpolate(init_guess, A)

# Solve forward problem
T = forward(a)
controls = File(os.path.join(output_dir, "control_iterations.pvd"))
a_viz = Function(A, name="ControlVisualisation")
# Define optimization objective function (cost function)
J = assemble(f * T * dx + alpha * inner(grad(a), grad(a)) * dx)

# Define control object for optimization
m = Control(a)
Jhat = ReducedFunctional(J, m)
J_CONTROL = Control(J)
# Define optimization bounds
lb, ub = 0.0, 1.0


class VolumeConstraint(InequalityConstraint):
    """Constraint to maintain volume fraction."""

    # ruff: noqa: N803
    def __init__(self, V):
        self.V = float(V)
        self.smass = assemble(TestFunction(A) * Constant(1) * dx)
        self.tmpvec = Function(A)

    def function(self, m):
        """Compute volume constraint value."""
        set_local(self.tmpvec, m)
        integral = self.smass.inner(self.tmpvec.vector())
        return [self.V - integral] if MPI.rank(MPI.comm_world) == 0 else []

    def jacobian(self, _m):
        """Compute Jacobian of volume constraint."""
        return [-self.smass]

    def output_workspace(self):
        """Return an object like the output of c(m) for calculations."""
        return [0.0]

    def length(self):
        """Return number of constraint components (1)."""
        return 1


# Define optimization problem
problem = MinimizationProblem(Jhat, bounds=(lb, ub), constraints=VolumeConstraint(vol_f))
# Define filename for IPOPT log
log_filename = os.path.join(output_dir, f"solution_V={vol_f}_w={width}.txt")
# Set optimization solver parameters
# Stop when the design has converged or the step limit is reached, and for no
# other reason. The solver also has a looser "acceptable" test, which ends a run
# once 15 steps in a row are under acceptable_tol. Setting acceptable_tol equal
# to tol switches that test off, because the strict test is always met first.
solver_params = {
    "tol": 1.0e-8,
    "acceptable_tol": 1.0e-8,
    "maximum_iterations": max_iter,
    "file_print_level": 5,
    "output_file": log_filename,
}
solver = IPOPTSolver(problem, parameters=solver_params)
# -------------------------------
# Store and Save Results
# -------------------------------

# Solve optimization problem
a_opt = solver.solve()
# Read the log file and extract objective values
# --- Extract Objective Values from the Log File ---
objective_values = []

# Open and read the log file
with open(log_filename) as f:
    for line in f:
        # Match lines that start with an iteration number followed by an objective value
        match = re.match(r"^\s*\d+\s+([-+]?\d*\.\d+e[-+]?\d+)", line)
        if match:
            objective_values.append(float(match.group(1)))  # Extract and convert to float

# Save optimized design
mesh_output = UnitCubeMesh(NN, NN, NN)
V_output = FunctionSpace(mesh_output, "CG", 1)
sol_output = a_opt
output_xdmf = XDMFFile(os.path.join(output_dir, f"final_solution_v={vol_f}_w={width}.xdmf"))
output_xdmf.write(a_opt)
# Now store the RES_OPTults of this run (x,y,v,w,a)
RES_OPTults = np.zeros(((NN + 1) ** 3, 1))
ind = 0
for xs in x_values:
    for ys in y_values:
        for zs in z_values:
            RES_OPTults[ind, 0] = a_opt(xs, ys, zs)
            ind = ind + 1
RES_OPTults = RES_OPTults.reshape(NN + 1, NN + 1, NN + 1)
output_npy = os.path.join(output_dir, f"hr_data_v_v={vol_f}_w={width}.npy")
np.save(output_npy, RES_OPTults)
xdmf_filename = XDMFFile(MPI.comm_world, os.path.join(output_dir, f"final_solution_v={vol_f}_w={width}_.xdmf"))
xdmf_filename.write(a_opt)
print(f"v={vol_f}")
print(f"w={width}")
# `[:, None]` to make the output array 2D:
np.savez(output_path, design=RES_OPTults, OptiStep=np.array(objective_values)[:, None])
for f in glob.glob("/home/fenics/shared/templates/RES_OPT/TEMP*"):
    os.remove(f)
