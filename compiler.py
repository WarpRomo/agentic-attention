"""Plug our own passes into tinygrad, without changing tinygrad.

A pass is a Python file in passes/. It can define up to five functions:

    graph(tensors)     rewrite the whole program, before it is split into kernels.
    early(ast, chip)   rewrite the kernel while it is still plain loops.
    plan(k)            choose how the loops are cut up: lanes, unrolling. True if it did.
    code(sink, chip)   rewrite the nearly finished code, for example how memory is read.
    render(chip)       how to print operations tinygrad doesn't know: (rules, header). OpenCL only.

It also says which chips it is for: CHIPS = ["CL"] is Intel through OpenCL, "CUDA" is NVIDIA.
"NPU" is Intel's NPU, where only `graph` is used (see npu.py).
NEEDS lists the passes it builds on, if any.
A function returns None to leave things as they are. If several passes have a plan, the last one
that accepts wins. `with use(passes):` switches them on for everything compiled inside, and `fired`
then says which passes changed which kernel.

A pass that crashes is skipped with a warning, so a program still compiles. With strict=True the
crash comes through. The checks use that, because a pass that crashes has to be fixed.
"""

import collections
import contextlib
import importlib.util
import warnings
from pathlib import Path

import tinygrad.codegen as codegen
import tinygrad.codegen.opt.heuristic as heuristic
from tinygrad import Device
from tinygrad.codegen.compile import schedule_cache
from tinygrad.helpers import Context
from tinygrad.renderer.cstyle import OpenCLRenderer
from tinygrad.uop.ops import PatternMatcher

HERE = Path(__file__).resolve().parent
fired = {}  # kernel name: the passes that changed it
latest = collections.deque(maxlen=4)  # what was compiled last, see look.py


def open_chip(chip):
    """Point tinygrad at a chip, and say clearly what's missing if that fails."""
    name = {"intel": "CL", "nvidia": "CUDA"}[chip]
    needs = {
        "intel": "an Intel GPU with its OpenCL driver and loader (see the README)",
        "nvidia": "an NVIDIA GPU with its driver (check with `nvidia-smi`)",
    }
    try:
        Device[name]
    except Exception as problem:
        raise SystemExit(f"Can't use --chip {chip}. It needs {needs[chip]}.\n{problem}") from None


def saved(folder=HERE / "passes"):
    """The passes in a folder, in order of name."""
    return [load(p) for p in sorted(Path(folder).glob("*.py"))]


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def attempt(p, hook, args, strict):
    """Run one function of a pass. None if the pass doesn't have it, or if it crashes."""
    if not hasattr(p, hook):
        return None
    try:
        return getattr(p, hook)(*args)
    except Exception as problem:
        if strict:
            raise
        text = f"The pass {p.__name__} crashed and was skipped: {type(problem).__name__}: {problem}"
        warnings.warn(text[:300], stacklevel=2)


@contextlib.contextmanager
def use(passes, strict=False):
    passes = [p for p in passes if Device.DEFAULT in p.CHIPS]
    plain_plan = heuristic.hand_coded_optimizations
    plain_code, plain_opts = codegen.memory_coalescing, codegen.apply_opts
    plain_graph, plain_schedule = codegen.get_kernel_graph, codegen.pm_schedule
    # The compiled matcher keeps the first get_kernel_graph it sees. This one looks it up each time.
    schedule = PatternMatcher(plain_schedule.patterns, compiled=False)
    plain_rules, plain_render = (
        OpenCLRenderer.string_rewrite,
        OpenCLRenderer.render_kernel,
    )

    now = []  # passes that changed the kernel being compiled. Kernels are compiled one by one.

    def graph(tensors):
        for p in passes:
            if (new := attempt(p, "graph", (tensors,), strict)) is not None:
                tensors = new
        return plain_graph(tensors)

    def early(ast, chip, **kwargs):
        now.clear()
        for p in passes:
            if (new := attempt(p, "early", (ast, chip), strict)) is not None:
                ast = new
                now.append(p.__name__)
        latest.append((ast, list(now)))
        return plain_opts(ast, chip, **kwargs)

    def plan(k):
        for p in reversed(passes):
            if attempt(p, "plan", (trial := k.copy(),), strict):
                now.append(p.__name__)
                return trial
        return plain_plan(k)

    def code(sink, chip):
        sink = plain_code(sink, chip)
        for p in passes:
            if (new := attempt(p, "code", (sink, chip), strict)) is not None:
                sink = new
                now.append(p.__name__)
        if sink.arg:
            # A pass that writes a whole kernel in `graph` names the kernel after itself.
            now.extend(p.__name__ for p in passes if sink.arg.function_name.startswith(p.__name__))
            fired[sink.arg.function_name] = list(dict.fromkeys(now))
        latest.append((sink, list(dict.fromkeys(now))))
        return sink

    def plug_in(graph, schedule, plan, code, opts, rules, render):
        codegen.get_kernel_graph, codegen.pm_schedule = graph, schedule
        heuristic.hand_coded_optimizations = plan
        codegen.memory_coalescing, codegen.apply_opts = code, opts
        OpenCLRenderer.string_rewrite, OpenCLRenderer.render_kernel = rules, render
        # tinygrad keeps finished kernels. Drop them, so the next compile uses the current passes.
        codegen.to_program_cache.clear()
        schedule_cache.clear()

    rules, render = plain_rules, plain_render
    for p in passes:
        if hasattr(p, "render") and (extra := p.render(OpenCLRenderer)):
            rules, render = extra[0] + rules, with_header(render, extra[1])
    plug_in(graph, schedule, plan, code, early, rules, render)
    try:
        # tinygrad's helper processes wouldn't have our passes, and its cache on disk doesn't know
        # which passes were on, so it would hand plain kernels to us and ours to plain tinygrad.
        with Context(PARALLEL=0, CACHELEVEL=0):
            yield
    finally:
        plug_in(
            plain_graph,
            plain_schedule,
            plain_plan,
            plain_code,
            plain_opts,
            plain_rules,
            plain_render,
        )


def with_header(render_kernel, header):
    return lambda self, *args, **kwargs: header(render_kernel(self, *args, **kwargs))
