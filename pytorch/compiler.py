"""Plug our own passes into PyTorch, without changing PyTorch.

    from pytorch.compiler import compile

    model = compile(model)      # torch.compile, with the passes in passes/

A pass is a Python file in passes/ with one function:

    graph(graph)    change the program's graph (torch.fx), in place. It runs before PyTorch's own
                    rewriting, so the graph is short and still looks like the code somebody wrote.

It also says which chips it is for: CHIPS = ["CUDA"] is NVIDIA. Helpers for passes:

    call(graph, function, *args)    add a call to any function. PyTorch compiles what it does, so a
                                    pass can also bring a whole kernel, written in Triton: make the
                                    answer with torch.empty and run the kernel on it with
                                    torch.library.wrap_triton(kernel)[grid](...)
    table(graph, tensor)            add a tensor that was worked out while compiling
    shape(node)                     the sizes of a tensor in the graph
    writes(node)                    does this step write into its first input?

The passes are for using a model, not for training it. If anything needs a gradient, they leave the
program alone. A pass that crashes is undone with a warning, so a program still compiles. With
strict=True the crash comes through. The checks use that, because such a pass has to be fixed.
"""

import importlib.util
import operator
import os
import types
import warnings
from functools import partial
from pathlib import Path

import torch
from torch._dynamo.source import SyntheticLocalSource
from torch._inductor.custom_graph_pass import CustomGraphPass

HERE = Path(__file__).resolve().parent
fired = []  # the passes that changed the last program, in any of its parts


def open_chip(chip):
    if chip != "nvidia" or not torch.cuda.is_available():
        raise SystemExit(f"PyTorch can't use --chip {chip} here. It needs an NVIDIA GPU.")


def saved(folder=HERE / "passes"):
    """The passes in a folder, in order of name."""
    return [load(p) for p in sorted(Path(folder).glob("*.py"))]


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compile(program, passes=None, strict=False, options=None, **settings):
    """torch.compile with our passes. It takes the same settings."""
    passes = saved() if passes is None else passes
    passes = [p for p in passes if os.environ.get("DEV", "CUDA") in p.CHIPS]

    all_parts = []  # PyTorch may cut a program into several graphs

    class Ours(CustomGraphPass):
        def __call__(self, graph):
            fired[:] = []
            if not any(needs_gradient(n) for n in graph.nodes):
                for p in passes:
                    run(p, graph, strict)
            all_parts.extend(p for p in fired if p not in all_parts)
            fired[:] = all_parts

        def uuid(self):
            return None  # so PyTorch doesn't keep what it compiled: it can't know our passes

    # Early: before PyTorch looks in its cache. Later, the tables that passes add don't work.
    ours = {"pre_grad_custom_pass": Ours(), "pre_grad_pass_timing": "early"}
    ours["force_disable_caches"] = True
    return torch.compile(program, options={**(options or {}), **ours}, **settings)


def run(p, graph, strict):
    """Run one pass, and note whether it changed something."""
    module, before = graph.owning_module, str(graph)
    unused = {n for n in graph.nodes if not n.users}
    spare = torch.fx.Graph()
    spare.output(spare.graph_copy(graph, {}))
    try:
        p.graph(graph)
        for n in reversed(list(graph.nodes)):  # what the pass left without a use
            if not n.users and n not in unused and n.op != "placeholder" and not writes(n):
                graph.erase_node(n)
        graph.lint()
    except Exception as problem:
        if strict:
            raise
        text = f"The pass {p.__name__} crashed and was skipped: {type(problem).__name__}: {problem}"
        warnings.warn(text[:300], stacklevel=2)
        put_back(graph, spare)
    else:
        if str(graph) != before:
            fired.append(p.__name__)
    module.recompile()


def put_back(graph, spare):
    """Make a graph what it was. Others hold on to this graph, and PyTorch keeps notes on its
    inputs, so those stay and the rest is copied back."""
    inputs, copies = (g.find_nodes(op="placeholder") for g in (graph, spare))
    for node in reversed(list(graph.nodes)):
        if node not in inputs:
            graph.erase_node(node)
    graph.output(graph.graph_copy(spare, dict(zip(copies, inputs, strict=True))))


def writes(n):
    """Does this step write into its first input? `x[i] = y`, `x += y`, `x.fill_(y)`"""
    name = n.target if isinstance(n.target, str) else getattr(n.target, "__name__", "")
    if n.op == "call_function" and getattr(operator, name, None) is n.target:
        return name == "setitem" or name in IN_PLACE
    return n.op.startswith("call") and name.endswith("_") and not name.endswith("__")


IN_PLACE = (
    "iadd iand iconcat ifloordiv ilshift imatmul imod imul ior ipow irshift isub itruediv ixor"
)
IN_PLACE = IN_PLACE.split()


def needs_gradient(node):
    value = node.meta.get("example_value")
    return torch.is_grad_enabled() and isinstance(value, torch.Tensor) and value.requires_grad


# ---- helpers for passes


def shape(node):
    return tuple(node.meta["example_value"].shape)


def pretend(graph):
    """The mode in which PyTorch only works out sizes and types."""
    values = (n.meta.get("example_value") for n in graph.nodes)
    return next(v.fake_mode for v in values if hasattr(v, "fake_mode"))


def call(graph, function, *args, **kwargs):
    """Add a call where graph.inserting_before(node) points to. Returns its node."""
    node = graph.call_function(function, args, kwargs)
    args, kwargs = torch.fx.map_arg((args, kwargs), lambda n: n.meta["example_value"])
    with pretend(graph):
        node.meta["example_value"] = function(*args, **kwargs)
    return node


def table(graph, tensor):
    """Add a tensor that was worked out while compiling. Returns its node."""
    module = graph.owning_module
    name = f"table_{len(list(module.buffers()))}"
    module.register_buffer(name, tensor)
    # torch.compile asks where each tensor comes from, and has no public way to tell it
    if (sources := getattr(module, "_param_name_to_source", None)) is not None:
        sources[name] = SyntheticLocalSource(name)
    node = graph.get_attr(name)
    node.meta["example_value"] = pretend(graph).from_tensor(tensor)
    return node


def fresh(program):
    """The same function as a new one. torch.compile keeps what it compiled for a function, so two
    versions of one would get the same code."""
    if isinstance(program, partial):
        return partial(fresh(program.func), *program.args, **program.keywords)
    if isinstance(program, types.FunctionType):
        code = program.__code__.replace()
        new = types.FunctionType(
            code, program.__globals__, program.__name__, program.__defaults__, program.__closure__
        )
        new.__kwdefaults__ = program.__kwdefaults__
        return new
    return program
