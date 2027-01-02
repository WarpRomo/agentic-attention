"""Plug our own passes into XLA, the compiler behind JAX, without changing either.

    from xla import compiler

    fast = compiler.jit(model)      # instead of jax.jit(model)

A pass is a Python file in passes/ with one function:

    graph(program)      change the program, in place, before XLA gets it

It also says which chips it is for: CHIPS = ["CUDA", "CPU"]. A program is a list of steps, such as

    %scores = f16[8,512,512] dot(%q, %k), lhs_batch_dims={0}, ...

and step.op is "dot", step.args are the steps it reads, step.shape is (8, 512, 512), step.dtype is
"f16" and step.rest is everything after the arguments. XLA's own list of steps:
https://openxla.org/xla/operation_semantics

The way in is jax.export. It gives a program as text before XLA sees it, and runs a changed one. It
works the same way on a CPU and an NVIDIA GPU. XLA still simplifies, fuses and compiles everything
afterwards.

A pass that crashes is undone with a warning. With strict=True, compiling fails instead.
The passes are for using a model, not for training it.
"""

import dataclasses
import importlib.util
import re
import warnings
from pathlib import Path

import jax
import numpy as np
from jax import export
from jax._src.config import trace_context
from jax._src.interpreters.mlir import make_ir_context
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import stablehlo
from jaxlib import _hlo, _jax

HERE = Path(__file__).resolve().parent
CHIPS = {"cpu": "CPU", "gpu": "CUDA"}
LINE = re.compile(r"\s*(ROOT )?%(\S+) = (\(.*?\)|\S+) ([\w-]+)\((.*?)\)((?:, .*)?)$")
fired = []  # the passes that changed the last program
crashed = []


class Step:
    def __init__(self, name, type, op, args, inside="", rest=""):
        self.name, self.type, self.op, self.args = name, type, op, args
        self.inside, self.rest = inside, rest

    @property
    def dtype(self):
        return self.type.split("[")[0]

    @property
    def shape(self):
        return tuple(int(x) for x in re.match(r"\w+\[([\d,]*)\]", self.type)[1].split(",") if x)

    def dims(self, what):
        """dims("lhs_batch_dims") of a step that says lhs_batch_dims={0,1} is (0, 1)"""
        found = re.search(rf"\b{what}={{([\d,]*)}}", self.rest)
        return tuple(int(x) for x in found[1].split(",") if x) if found else ()


class Program:
    def __init__(self, text):
        text = re.sub(r"(\w\[[\d,]*\]){[\d,]*}", r"\1", text)  # the order in memory is up to XLA
        text = re.sub(r", metadata={.*}", "", text)
        before, self.main, after = re.split(r"^(ENTRY .*\n)", text, maxsplit=1, flags=re.M)
        self.others, (body, self.end) = before, after.split("\n}", 1)
        self.steps, self.count = {}, 0
        small = re.findall(r"^%(\S+) \(.*{\n((?:  .*\n)*)}", before, flags=re.M)
        self.root = self.read(body, dict(small))
        tidy(self)

    def read(self, body, functions, given=None, prefix=""):
        """Add the steps of a function, and of what it calls. Returns its last one."""
        here = {}
        for line in body.strip("\n").split("\n"):
            last, name, type, op, inside, rest = LINE.match(line).groups()
            args = [here[x] for x in re.findall(r"%([\w.-]+)", inside)]
            if op == "parameter" and given is not None:
                here[name] = given[int(inside)]
            elif op == "call":
                called = re.search(r"to_apply=%([\w.-]+)", rest)[1]
                here[name] = self.read(functions[called], functions, args, f"{prefix}{name}.")
            else:
                step = Step(prefix + name, type, op, args, "" if args else inside, rest)
                here[name] = self.steps[step.name] = step
            if last:
                root = here[name]
        return root

    def text(self):
        """Steps that nobody needs are left out, and each comes after what it reads."""
        lines, seen = [], set()
        needed = [s for s in self.steps.values() if s.op == "parameter"] + [self.root]
        todo = [(s, False) for s in reversed(needed)]
        while todo:
            step, ready = todo.pop()
            if ready:
                inside = ", ".join(f"%{a.name}" for a in step.args) or step.inside
                root = "ROOT " if step is self.root else ""
                lines.append(f"  {root}%{step.name} = {step.type} {step.op}({inside}){step.rest}")
            elif step not in seen:
                seen.add(step)
                todo += [(step, True)] + [(a, False) for a in reversed(step.args)]
        return f"{self.others}{self.main}" + "\n".join(lines) + "\n}" + self.end

    def users(self, step):
        return [s for s in self.steps.values() if step in s.args]

    def function(self, step):
        """The name of the one step in the function that a reduce applies, such as "add"."""
        name = re.search(r"to_apply=%([\w.-]+)", step.rest)[1]
        body = re.search(rf"^%{re.escape(name)} \(.*{{\n((?:  .*\n)*)}}", self.others, flags=re.M)[
            1
        ]
        ops = [LINE.match(line)[4] for line in body.splitlines()]
        return ops[2] if len(ops) == 3 and ops[:2] == ["parameter"] * 2 else None

    def add(self, op, dtype, shape, *args, inside="", rest=""):
        self.count += 1
        type = f"{dtype}[{','.join(map(str, shape))}]"
        step = Step(f"ours.{self.count}", type, op, list(args), inside, rest and f", {rest}")
        self.steps[step.name] = step
        return step

    def replace(self, old, new):
        for step in self.steps.values():
            if step is not new:
                step.args = [new if a is old else a for a in step.args]
        if self.root is old:
            self.root = new

    # ---- shortcuts for common steps

    def number(self, x, dtype, shape=()):
        """The same number everywhere."""
        one = self.add("constant", dtype, (), inside=str(x))
        return self.add("broadcast", dtype, shape, one, rest="dimensions={}") if shape else one

    def spread(self, x, shape, dims):
        """Repeat x. Its dimensions become dims of the new one."""
        dims = ",".join(map(str, dims))
        return self.add("broadcast", x.dtype, shape, x, rest=f"dimensions={{{dims}}}")

    def cut(self, x, axis, start, stop):
        shape = [stop - start if i == axis else n for i, n in enumerate(x.shape)]
        parts = [(start, stop) if i == axis else (0, n) for i, n in enumerate(x.shape)]
        text = ", ".join(f"[{a}:{b}]" for a, b in parts)
        return self.add("slice", x.dtype, shape, x, rest=f"slice={{{text}}}")

    def reduce(self, how, x, start, axis):
        """how is "add", "maximum" or another step for two numbers."""
        name, t = f"ours_{how}_{x.dtype}", x.dtype
        if f"%{name} " not in self.others:
            self.others += (
                f"%{name} (a: {t}[], b: {t}[]) -> {t}[] {{\n  %a = {t}[] parameter(0)\n"
                f"  %b = {t}[] parameter(1)\n  ROOT %c = {t}[] {how}(%a, %b)\n}}\n\n"
            )
        shape = [n for i, n in enumerate(x.shape) if i != axis]
        rest = f"dimensions={{{axis}}}, to_apply=%{name}"
        return self.add("reduce", t, shape, x, self.number(start, t), rest=rest)


def saved(folder=HERE / "passes"):
    """The passes in a folder, in order of name."""
    return [load(p) for p in sorted(Path(folder).glob("*.py"))]


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tidy(program):
    """Take out steps that do nothing. JAX writes many of them, and passes needn't know them."""
    for step in list(program.steps.values()):
        new = first = step.args[0] if step.args else None
        if step.op in ("reshape", "broadcast") and first.type == step.type:
            same = step.op == "reshape" or step.dims("dimensions") == tuple(range(len(step.shape)))
            new = first if same else None
        elif step.op == "reshape" and first.op == "reshape":
            step.args = [first.args[0]]
            new = first.args[0] if first.args[0].type == step.type else None
        elif step.op == "maximum" and is_number(step.args[1], "-inf"):
            new = first
        else:
            new = None
        if new:
            program.replace(step, new)


def is_number(step, text):
    """Is it this number everywhere?"""
    while step.op == "broadcast":
        step = step.args[0]
    return step.op == "constant" and step.shape == () and step.inside == text


def jit(program, passes=None, strict=False):
    """jax.jit with our passes. Every new size of the inputs is another compile."""
    passes, ready = saved() if passes is None else passes, {}

    plain = jax.jit(program)

    def call(*args, **kwargs):
        leaves, form = jax.tree.flatten((args, kwargs))
        if not all(map(on_this_chip, leaves)):
            return plain(*args, **kwargs)
        key = (
            form,
            trace_context(),
            *((jax.numpy.shape(x), jax.numpy.result_type(x), is_weak(x)) for x in leaves),
        )
        if key not in ready:
            ready[key] = jax.jit(change(program, passes, strict, args, kwargs))
        try:
            return ready[key](*args, **kwargs)
        except (NotImplementedError, TypeError, ValueError) as problem:
            text = "Under vmap and jvp our passes do nothing. Use jit(vmap(f)). JAX says: "
            warnings.warn(f"{text}{problem}"[:300], stacklevel=2)
            return plain(*args, **kwargs)

    return call


def is_weak(x):
    """Does x take the type of what it meets? A plain Python number does."""
    number = isinstance(x, (bool, int, float, complex)) and not isinstance(x, np.generic)
    return getattr(x, "weak_type", number)


def on_this_chip(x):
    """Numbers on another chip than JAX's first one stay with plain JAX."""
    if not isinstance(x, jax.Array) or isinstance(x, jax.core.Tracer):
        return True
    return all(d.platform == jax.default_backend() for d in x.devices())


def change(program, passes, strict, args, kwargs):
    """The program with our passes, as a function that JAX can compile."""
    chip = CHIPS.get(jax.default_backend())
    try:
        found = export.export(jax.jit(program))(*args, **kwargs)
    except Exception as problem:  # noqa: BLE001, it calls Python itself, or a library, or is wrong
        fired[:], crashed[:] = [], []
        text = "JAX can't export this program, so our passes leave it alone: "
        warnings.warn(f"{text}{problem}"[:300], stacklevel=3)
        return program
    code = _jax.mlir.mlir_module_to_xla_computation(found.mlir_module(), use_tuple_args=False)
    new = run(
        [p for p in passes if chip in p.CHIPS],
        strict,
        code.as_serialized_hlo_module_proto(),
    )
    if new is None:
        return program
    with make_ir_context():
        module = ir.Module.parse(_jax.mlir.hlo_to_stablehlo(new))
        code = _jax.mlir.serialize_portable_artifact(module, stablehlo.get_current_version())
    return dataclasses.replace(found, mlir_module_serialized=code).call


def readable(text):
    """XLA reads it, so its grammar is right, and JAX does, so its shapes and types are too."""
    given = _hlo.hlo_module_from_text(text).as_serialized_hlo_module_proto()
    with make_ir_context():
        ir.Module.parse(_jax.mlir.hlo_to_stablehlo(given))


def run(passes, strict, given):
    """Takes a program as bytes. Gives back the changed one, or None if no pass did anything."""
    fired[:], crashed[:] = [], []
    look = _hlo.HloPrintOptions()
    look.print_large_constants, look.print_metadata, look.include_layout_in_shapes = (
        True,
        False,
        False,
    )
    text = before = _hlo.HloModule.from_serialized_hlo_module_proto(given).to_string(look)
    for p in passes:
        try:
            program = Program(text)
            same = program.text()
            p.graph(program)
            if (new := program.text()) != same:
                readable(new)
                fired.append(p.__name__)
                text = new
        except Exception as problem:  # noqa: BLE001
            crashed.append(f"{p.__name__}: {type(problem).__name__}: {problem}")
            if strict:
                raise
            warnings.warn(f"The pass {crashed[-1]} was skipped"[:300], stacklevel=2)
    if text == before:
        return None
    return _hlo.hlo_module_from_text(text).as_serialized_hlo_module_proto()
