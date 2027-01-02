"""The compilers that the loop can improve. What's in here is all it knows about them.

Each one has a folder with the same files, and the loop calls the same functions in them:

    compiler.py    what a pass is and where it plugs in. saved(folder) loads a folder of passes
    programs.py    PRACTICE and FAMILIES: {name: (function, sizes of its inputs)}
    measure.py     measure, steps and same_code: time a program, its kernels, and compare its code
    checks.py      in_parallel: every check that passes have to survive
    look.py        shows an agent one check or program with its passes
    prompt.md, lessons.md and passes/

tinygrad's are next to this file, PyTorch's are in pytorch/ and JAX's in xla/. The environment
variable COMPILER says which one to use, and the loop has to run in the Python that has it
installed.
"""

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Compiler:
    name: str
    package: str  # agents may read its source
    folder: Path
    plain: str  # what passes are compared with
    chips: tuple
    skip: tuple  # parts of its source that agents don't need
    opens: str  # Python code that fails if it can't use the chip in sys.argv[1]

    def source(self):
        copy = HERE / f"{self.package}-source"  # a workspace has its own, see loop.py
        return copy if copy.exists() else Path(importlib.util.find_spec(self.package).origin).parent


ALL = {
    "tinygrad": Compiler(
        name="tinygrad",
        package="tinygrad",
        folder=HERE,
        plain="plain tinygrad",
        chips=("CL", "CUDA", "NPU"),
        skip=("*.uir", "*.so"),
        opens="import sys, tinygrad; tinygrad.Device[sys.argv[1]]",
    ),
    "pytorch": Compiler(
        name="PyTorch",
        package="torch",
        folder=HERE / "pytorch",
        plain="PyTorch at its best",  # see measure.py there
        chips=("CUDA",),
        skip=("*.so*", "*.a", "bin", "include", "lib", "share", "testing", "test"),
        opens="import sys, torch; torch.zeros(1, device=sys.argv[1].lower())",
    ),
    "jax": Compiler(
        name="JAX",
        package="jax",
        folder=HERE / "xla",
        plain="JAX at its best",  # see measure.py there
        chips=("CUDA", "CPU"),
        skip=("*.so*", "testing", "tools", "example_libraries"),
        opens="import sys, jax; jax.devices(sys.argv[1].lower())",
    ),
}


def now():
    return ALL[os.environ.get("COMPILER", "tinygrad")]


def use(name=None):
    """Make `import measure` and so on find the files of this compiler."""
    if name:
        os.environ["COMPILER"] = name
    if (folder := str(now().folder)) != str(HERE) and folder not in sys.path:
        sys.path.insert(0, folder)
