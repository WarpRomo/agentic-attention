"""Plug our own passes into tinygrad, without changing tinygrad.

A pass is a small Python file in passes/. It can define up to three functions:

    plan(k)            choose how the loops are cut up: lanes, unrolling, groups. Return True if it did.
    code(sink, chip)   rewrite the nearly finished code, for example how memory is read.
    render(chip)       how to print operations that tinygrad doesn't know. Returns (rules, header).

`with use(passes):` switches them on. Everything compiled inside goes through them.
"""

import contextlib
import importlib.util
from pathlib import Path

import tinygrad.codegen as codegen
import tinygrad.codegen.opt.heuristic as heuristic
from tinygrad.codegen.compile import schedule_cache
from tinygrad.renderer import cstyle

HERE = Path(__file__).resolve().parent


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def use(passes):
    plain_plan = heuristic.hand_coded_optimizations
    plain_code = codegen.memory_coalescing
    chips = [cstyle.OpenCLRenderer, cstyle.CUDARenderer]
    saved = [(c, c.__dict__.get("string_rewrite"), c.__dict__.get("render_kernel")) for c in chips]

    def plan(k):
        for p in passes:
            if hasattr(p, "plan") and p.plan(trial := k.copy()):
                return trial
        return plain_plan(k)

    def code(sink, chip):
        sink = plain_code(sink, chip)
        for p in passes:
            if hasattr(p, "code") and (new := p.code(sink, chip)) is not None:
                sink = new
        return sink

    heuristic.hand_coded_optimizations, codegen.memory_coalescing = plan, code
    for chip in chips:
        for p in passes:
            if hasattr(p, "render") and (extra := p.render(chip)):
                rules, header = extra
                chip.string_rewrite = rules + chip.string_rewrite
                chip.render_kernel = with_header(chip.render_kernel, header)
    forget()
    try:
        yield
    finally:
        heuristic.hand_coded_optimizations, codegen.memory_coalescing = plain_plan, plain_code
        for chip, rules, render in saved:
            for name, old in (("string_rewrite", rules), ("render_kernel", render)):
                if old is not None:
                    setattr(chip, name, old)
                elif name in chip.__dict__:
                    delattr(chip, name)
        forget()


def forget():
    """tinygrad keeps finished kernels. Drop them, so the next compile uses the current passes."""
    codegen.to_program_cache.clear()
    schedule_cache.clear()


def with_header(render_kernel, header):
    def render(self, *args, **kwargs):
        return header(render_kernel(self, *args, **kwargs))

    return render
