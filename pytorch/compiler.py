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
    writes(node)                    does this step write into something it reads?
    written(node)                   the nodes that it writes into

The passes are for using a model, not for training it. If anything needs a gradient, they leave the
program alone. The same goes for code inside vmap, and for tensors with a class of their own.
A pass that crashes is undone with a warning, so a program still compiles. With
strict=True the crash comes through. The checks use that, because such a pass has to be fixed.
"""

import importlib.util
import os
import types
import warnings
from functools import partial
from pathlib import Path

import torch
from torch._dynamo.source import SyntheticLocalSource
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch._subclasses.fake_tensor import FakeTensor
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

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


def compile(program, passes=None, strict=False, options=None, mode=None, **settings):
    """torch.compile with our passes. It takes the same settings."""
    passes = saved() if passes is None else passes
    passes = [p for p in passes if os.environ.get("DEV", "CUDA") in p.CHIPS]

    all_parts = []  # PyTorch may cut a program into several graphs

    class Ours(CustomGraphPass):
        def __call__(self, graph):
            fired[:] = []
            if not any(needs_gradient(n) or is_special(n) for n in graph.nodes):
                for p in passes:
                    run(p, graph, strict)
            all_parts.extend(p for p in fired if p not in all_parts)
            fired[:] = all_parts

        def uuid(self):
            return None  # so PyTorch doesn't keep what it compiled: it can't know our passes

    # Early: before PyTorch looks in its cache. Later, the tables that passes add don't work.
    ours = {"pre_grad_custom_pass": Ours(), "pre_grad_pass_timing": "early"}
    ours["force_disable_caches"] = True
    if mode not in (None, "default"):  # torch.compile takes a mode or options, and we need options
        options = torch._inductor.list_mode_options(mode) | (options or {})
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
    """Does this step write into something it reads? As in `x[i] = y` and `relu(x, inplace=True)`"""
    return bool(written(n))


def written(n):
    """The steps whose tensors this one writes into. If it can't be tried out, all that it reads."""
    if n.meta.get("written", (None,))[0] is not n:  # a copy of a step has the notes of the first
        n.meta["written"] = n, try_out(n)
    return n.meta["written"][1]


def try_out(n):
    """Run one step on copies that only have sizes, and see what it writes into."""
    values = {x: x.meta.get("example_value") for x in n.all_input_nodes}
    tensors = {x: v for x, v in values.items() if isinstance(v, torch.Tensor)}
    if not n.op.startswith("call") or not tensors:
        return set()
    try:
        with torch.no_grad(), next(iter(tensors.values())).fake_mode:
            values |= {x: v.detach().clone() for x, v in tensors.items()}
            before = {x: values[x].untyped_storage() for x in tensors}  # `set_` swaps it
            args, kwargs = torch.fx.map_arg((n.args, n.kwargs), values.__getitem__)
            with Watch() as watch:
                if n.op == "call_method":
                    getattr(args[0], n.target)(*args[1:], **kwargs)
                elif n.op == "call_module":
                    n.graph.owning_module.get_submodule(n.target)(*args, **kwargs)
                else:
                    n.target(*args, **kwargs)
        return {x for x in tensors if before[x]._cdata in watch.places}
    except Exception:  # noqa: BLE001, then nobody knows, and a missed speedup is fine
        return set(tensors)


def place(tensor):
    return tensor.untyped_storage()._cdata


class Watch(TorchDispatchMode):
    """Notes what is written into. PyTorch's operators all say which of their inputs they change."""

    def __init__(self):
        super().__init__()
        self.places = set()

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if hasattr(function, "_schema"):
            for i, x in enumerate(function._schema.arguments):
                if x.alias_info and x.alias_info.is_write:
                    given = args[i] if i < len(args) else kwargs.get(x.name)
                    self.places |= {
                        place(t) for t in tree_leaves(given) if isinstance(t, torch.Tensor)
                    }
        return function(*args, **kwargs)


def needs_gradient(node):
    value = node.meta.get("example_value")
    return torch.is_grad_enabled() and isinstance(value, torch.Tensor) and value.requires_grad


def is_special(node):
    """Is this a step of vmap and the like, or a tensor with a class of its own? There an operation
    can mean something else, and PyTorch can't put a kernel of ours in."""
    value = node.meta.get("example_value")
    usual = type(value) in (torch.Tensor, torch.nn.Parameter) or isinstance(value, FakeTensor)
    strange = isinstance(value, torch.Tensor) and not usual
    return strange or "functorch" in (getattr(node.target, "__module__", None) or "")


# ---- helpers for passes


def shape(node):
    return tuple(node.meta["example_value"].shape)


def too_far(*nodes):
    """Does a position in one of these tensors not fit in 32 bits, as it is or copied into one piece?
    Kernels count positions in 32 bits. A small view of a large table can have its rows far apart."""
    values = [n.meta["example_value"] for n in nodes]
    last = [sum((s - 1) * t for s, t in zip(v.shape, v.stride(), strict=True)) for v in values]
    return max(*last, *(v.numel() for v in values)) >= 2**31


def chooses_attention(graph):
    """Does this program, or a setting, say which of PyTorch's attention kernels may run? They
    round differently, so somebody may count on the one they chose."""
    chip = torch.backends.cuda
    usual = chip.flash_sdp_enabled() and chip.mem_efficient_sdp_enabled()
    return not usual or any("sdp" in getattr(n.target, "__name__", "") for n in graph.nodes)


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
