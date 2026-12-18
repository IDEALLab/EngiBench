"""Shared functionality between 2D and 3D."""

import os
from pathlib import Path
import shutil
from typing import Any

from engibench.utils import cli
from engibench.utils import container


def run_container_script(
    image: str,
    script: Path,
    args: tuple[Any, ...],
    output_path: str,
    stdin: bytes | None = None,
) -> str:
    """Run a script inside container."""
    output_path = f"templates/output_by_pid/{os.getpid()}/{output_path}"
    cli_module_path = cli.__file__

    # Copy required stuff to a templates subfolder.
    # We cannot just mount, as the engibench folder might not be a subfolder of
    # `os.getcwd()`.
    os.makedirs("templates/engibench/utils", exist_ok=True)
    shutil.copy(cli_module_path, "templates/engibench/utils")
    shutil.copy(script, "templates/")

    # Keep the FEniCS JIT cache on the host, otherwise every container run recompiles all forms.
    jit_cache = Path(os.environ.get("SCRATCH") or Path.home(), ".cache", "engibench", "dijitso")
    jit_cache.mkdir(parents=True, exist_ok=True)

    # The image's math library, OpenBLAS, picks its code path from the processor it finds. The
    # image is from March 2024. On Intel Xeon 6 processors the path it picks makes the linear
    # solve return NaN, and the solver then reports that it did not converge. Haswell is a fixed
    # path that gives the same result on every processor tried. It needs AVX2, which x86-64
    # processors have had since 2013. Set OPENBLAS_CORETYPE on the host to choose another.
    openblas_code_path = os.environ.get("OPENBLAS_CORETYPE", "Haswell")

    container.run(
        command=[
            "python3",
            f"/home/fenics/shared/templates/{script.name}",
            *(str(arg) for arg in args),
            "/home/fenics/shared/" + output_path,
        ],
        image=image,
        name="dolfin",
        mounts=[
            (os.getcwd(), "/home/fenics/shared"),
            (cli_module_path, "/home/fenics/shared/templates/engibench/utils/cli.py"),
            (str(jit_cache), "/home/fenics/.cache/dijitso"),
        ],
        env={"DIJITSO_CACHE_DIR": "/home/fenics/.cache/dijitso", "OPENBLAS_CORETYPE": openblas_code_path},
        stdin=stdin,
    )
    return output_path


def load_float(path: str) -> float:
    """Load a float from a file."""
    with open(path, "rb") as fp:
        return float(fp.read())
