"""Plug our own passes into tinygrad, without changing tinygrad.

A pass is a small Python file in passes/. It can define up to four functions:

    early(ast, chip)   rewrite the kernel while it is still plain loops.
    plan(k)            choose how the loops are cut up: lanes, unrolling. True if it did.
    code(sink, chip)   rewrite the nearly finished code, for example how memory is read.
    render(chip)       how to print operations tinygrad doesn't know: (rules, header). OpenCL only.

It also says which chips it is for: CHIPS = ["CL"] is Intel through OpenCL, "CUDA" is NVIDIA.
A function returns None to leave things as they are. If several passes have a plan, the last one
that accepts wins. `with use(passes):` switches them on for everything compiled inside.
"""

import contextlib
import importlib.util
from pathlib import Path

import tinygrad.codegen as codegen
import tinygrad.codegen.opt.heuristic as heuristic
from tinygrad import Device
from tinygrad.codegen.compile import schedule_cache
from tinygrad.renderer.cstyle import OpenCLRenderer

HERE = Path(__file__).resolve().parent


def saved(folder=HERE / "passes"):
    """The passes in a folder, in order of name."""
    return [load(p) for p in sorted(Path(folder).glob("*.py"))]


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def use(passes):
    passes = [p for p in passes if Device.DEFAULT in p.CHIPS]
    plain_plan = heuristic.hand_coded_optimizations
    plain_code, plain_opts = codegen.memory_coalescing, codegen.apply_opts
    plain_rules, plain_render = OpenCLRenderer.string_rewrite, OpenCLRenderer.render_kernel

    def early(ast, chip, **kwargs):
        for p in passes:
            if hasattr(p, "early") and (new := p.early(ast, chip)) is not None:
                ast = new
        return plain_opts(ast, chip, **kwargs)

    def plan(k):
        for p in reversed(passes):
            if hasattr(p, "plan") and p.plan(trial := k.copy()):
                return trial
        return plain_plan(k)

    def code(sink, chip):
        sink = plain_code(sink, chip)
        for p in passes:
            if hasattr(p, "code") and (new := p.code(sink, chip)) is not None:
                sink = new
        return sink

    def plug_in(plan, code, opts, rules, render):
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
    plug_in(plan, code, early, rules, render)
    try:
        yield
    finally:
        plug_in(plain_plan, plain_code, plain_opts, plain_rules, plain_render)


def with_header(render_kernel, header):
    return lambda self, *args, **kwargs: header(render_kernel(self, *args, **kwargs))
