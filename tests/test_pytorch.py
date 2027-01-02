"""PyTorch with our passes. Needs PyTorch and an NVIDIA GPU, and is skipped without them."""

import contextlib
import sys
import types
import warnings
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("no NVIDIA GPU", allow_module_level=True)

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from pytorch import compiler  # noqa: E402


def causal(q, k, v):
    seen = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool, device=q.device).tril()
    scores = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    return scores.masked_fill(~seen, -float("inf")).softmax(-1) @ v


def scaled(q, k, v):
    return (q @ k.transpose(-1, -2)).sigmoid() @ v * 2.0


def inputs(tokens=300):
    at = torch.Generator("cuda").manual_seed(0)
    return [torch.randn(1, 2, tokens, 32, generator=at, device="cuda") for _ in range(3)]


def a_pass(graph, name="mine"):
    return types.SimpleNamespace(CHIPS=["CUDA"], __name__=name, graph=graph)


def doubled(graph):
    """Changes the 2.0 at the end of `scaled` to 4.0."""
    for n in graph.nodes:
        if 2.0 in n.args:
            n.args = tuple(4.0 if a == 2.0 else a for a in n.args)


def same(a, b):
    return torch.allclose(a, b, atol=1e-4)


def test_our_pass_changes_ordinary_code():
    args = inputs()
    with torch.no_grad():
        out = compiler.compile(compiler.fresh(causal))(*args)
    assert compiler.fired == ["skip_hidden"] and same(out, causal(*args))


def test_passes_leave_training_alone():
    args = [x.requires_grad_() for x in inputs()]
    compiler.compile(compiler.fresh(causal))(*args).sum().backward()
    assert compiler.fired == [] and args[0].grad is not None


def test_a_model_on_the_cpu_is_left_alone():
    q, k, v = (x.cpu().float() for x in inputs())
    with torch.no_grad():
        out = compiler.compile(causal, strict=True)(q, k, v)
    assert compiler.fired == [] and torch.allclose(out, causal(q, k, v), atol=1e-4)


def test_writes_into_memory_survive():
    """PyTorch's own clean-up would drop them, because nothing uses what they return."""

    def program(x):
        y = x * 2
        y[:, :, :1].fill_(7.0)
        y[..., 3] = 1.0
        return y

    x = inputs()[0]
    with torch.no_grad():
        out = compiler.compile(program, [a_pass(lambda graph: None)], strict=True)(x)
    assert same(out, program(x)) and compiler.fired == []


def test_a_model_keeps_its_own_weights_and_answers():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.turn = torch.nn.Linear(32, 32)

        def forward(self, x):
            return causal(self.turn(x), x, x)

    model, x = Model().cuda(), inputs()[0]
    with torch.no_grad():
        out = compiler.compile(model)(x)
        assert compiler.fired == ["skip_hidden"] and same(out, model(x))


def test_every_pass_is_on():
    def layer(x, w, b):
        return torch.nn.functional.gelu(x @ w + b)

    at = torch.Generator("cuda").manual_seed(0)
    sizes = ((197, 256), (256, 512), (512,))
    args = [torch.randn(*s, generator=at, device="cuda").half() / 16 for s in sizes]
    with torch.no_grad():
        out = compiler.compile(compiler.fresh(layer))(*args)
    assert compiler.fired == ["fuse_linear"] and torch.allclose(out, layer(*args), atol=1e-2)


def test_two_versions_of_one_program_get_their_own_code():
    args = inputs()
    with torch.no_grad():
        plain = compiler.compile(compiler.fresh(scaled), [])(*args)
        ours = compiler.compile(compiler.fresh(scaled), [a_pass(doubled)])(*args)
    assert same(plain, scaled(*args)) and same(ours, 2 * plain)


@pytest.mark.parametrize("strict", [True, False])
def test_a_pass_that_crashes_is_undone(strict):
    def half_done(graph):
        doubled(graph)
        raise ValueError("oops")

    args, program = inputs(), compiler.fresh(scaled)
    ours = compiler.compile(program, [a_pass(half_done)], strict=strict)
    with torch.no_grad(), warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        with pytest.raises(Exception, match="oops") if strict else contextlib.nullcontext():
            assert same(ours(*args), scaled(*args))
            assert compiler.fired == [] and any("oops" in str(w.message) for w in said)


def test_a_pass_can_bring_a_table_and_a_kernel():
    def graph(graph):
        answer = next(n for n in graph.nodes if n.op == "output").args[0][0]
        with graph.inserting_after(answer):
            ten = compiler.table(graph, torch.full((32,), 10.0, device="cuda"))
        with graph.inserting_after(ten):
            new = compiler.call(graph, plus, answer, ten)
        answer.replace_all_uses_with(new, lambda user: user is not new)

    args = inputs()
    with torch.no_grad():
        out = compiler.compile(compiler.fresh(scaled), [a_pass(graph)], strict=True)(*args)
    assert same(out, scaled(*args) + 10)


def plus(x, y):
    import kernel_for_test

    out = torch.empty_like(x)
    kernel = torch.library.wrap_triton(kernel_for_test.add)
    kernel[(x.numel() // 32,)](x, y, out, 32)
    return out


def test_it_takes_a_mode_like_torch_compile():
    args = inputs()
    with torch.no_grad():
        out = compiler.compile(compiler.fresh(causal), mode="reduce-overhead")(*args)
    assert compiler.fired == ["skip_hidden"] and same(out, causal(*args))


F = torch.nn.functional
WRITE = [
    lambda x, y: F.relu(x, inplace=True),
    lambda x, y: F.relu(x, True),
    lambda x, y: torch.add(y, 1, out=x),
    lambda x, y: x.mul_(2),
    lambda x, y: x.__iadd__(1),
    lambda x, y: torch.ops.aten.mul_.Scalar(x, 2),
    lambda x, y: F.normalize(y, 2.0, -1, 1e-12, x),
    lambda x, y: F.embedding(y[0].long(), x, None, 0.01),
    lambda x, y: torch._foreach_mul_([y + 1, x], 2),
    lambda x, y: x.t_(),
    lambda x, y: x.set_(y * 2),
]
ONLY_READ = [
    lambda x, y: F.relu(x),
    lambda x, y: F.relu(x, inplace=False),
    lambda x, y: F.embedding(y[0].long(), x),
    lambda x, y: F.dropout(x, 0.5, training=False),
    lambda x, y: x.view(-1)[2:] * 2,
    lambda x, y: (x @ y).softmax(-1),
    lambda x, y: torch.nn.functional.scaled_dot_product_attention(x, y, y),
]


@pytest.mark.parametrize("program", WRITE + ONLY_READ)
def test_it_sees_every_way_to_write_into_a_tensor(program):
    """And which tensor it is. The metadata of a tensor counts as the tensor."""
    seen = {}

    def look(graph):
        x = next(n for n in graph.nodes if n.op.startswith("call"))  # the first step makes it
        before = {n: n.meta["example_value"].shape for n in graph.find_nodes(op="placeholder")}
        seen["x"] = any(x in compiler.written(n) for n in graph.nodes)
        assert before == {n: n.meta["example_value"].shape for n in before}

    torch._dynamo.reset()  # it gives up after eight versions of one line of code
    with torch.no_grad():
        x, y = torch.ones(4, 4, device="cuda"), torch.ones(4, 4, device="cuda")

        def inside(x, y):
            x = x + 1  # on an input, PyTorch runs some of these steps outside of the graph
            return program(x, y), x * 1

        compiler.compile(inside, [a_pass(look)], strict=True)(x, y)
    assert seen["x"] == (program in WRITE)


class Scaled(torch.Tensor):
    """Weights kept as whole numbers and a scale. From outside they look like 16-bit numbers."""

    @staticmethod
    def __new__(cls, numbers, scale):
        kind = {"dtype": scale.dtype, "device": scale.device}
        return torch.Tensor._make_wrapper_subclass(cls, numbers.shape, **kind)

    def __init__(self, numbers, scale):
        self.numbers, self.scale = numbers, scale

    __torch_function__ = torch._C._disabled_torch_function_impl

    def __tensor_flatten__(self):
        return ["numbers", "scale"], None

    @staticmethod
    def __tensor_unflatten__(inner, meta, size, stride):
        return Scaled(inner["numbers"], inner["scale"])

    @classmethod
    def __torch_dispatch__(cls, function, types, args=(), kwargs=None):
        if function in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            return cls(function(args[0].numbers), function(args[0].scale))
        args = [a.numbers.to(a.scale.dtype) * a.scale if isinstance(a, cls) else a for a in args]
        return function(*args, **(kwargs or {}))


def test_a_tensor_with_a_class_of_its_own_is_left_alone():
    x = torch.ones(17, 64, device="cuda").half()
    numbers = torch.randint(-9, 9, (64, 64), device="cuda", dtype=torch.int8)
    weights = Scaled(numbers, torch.full((64,), 0.5, device="cuda").half())
    with torch.no_grad():
        out = compiler.compile(lambda x, w: x @ w, compiler.saved(), strict=True)(x, weights)
    assert compiler.fired == [] and same(out, x @ (numbers.half() * 0.5))


def test_a_softmax_that_gets_a_type_is_left_alone():
    """The values have 32 bits, and are too large for the 16 bits of the queries."""

    def program(q, k, v):
        seen = torch.ones(512, 512, dtype=torch.bool, device="cuda").tril().triu(-7)
        scores = (q @ k.transpose(-2, -1)).masked_fill(~seen, -float("inf"))
        return torch.softmax(scores, -1, torch.float32) @ v

    q, k, v = inputs(512)
    args = q.half(), k.half(), v.abs() * 1e5
    with torch.no_grad():
        out = compiler.compile(compiler.fresh(program), strict=True)(*args)
    assert compiler.fired == [] and torch.allclose(out, program(*args), rtol=1e-2)


@pytest.mark.parametrize("name", ["fuse_linear", "trim_attention", "fuse_sigmoid"])
def test_rows_too_far_apart_for_32_bits_are_left_alone(name):
    """A small view of a large table. The tensors here only have sizes, and no memory."""
    takes = {p.__name__: p for p in compiler.saved()}[name]
    graph, mode = torch.fx.Graph(), FakeTensorMode()
    last = (2**31 - 40) // 69  # the largest step between 70 rows of 40 that fits

    def node(value):
        n = graph.placeholder("x")
        n.meta["example_value"] = value
        return n

    def taken(far, step):
        with mode:
            steps = [step if i == far else 40 for i in range(3)]
            size = [(70, 40) if name == "fuse_linear" else (1, 1, 70, 40)] * 3
            a = [
                torch.empty(69 * by + 40, dtype=torch.half, device="cuda").as_strided(
                    s, [70 * by] * (len(s) - 2) + [by, 1]
                )
                for s, by in zip(size, steps, strict=True)
            ]
            scores = a[0] @ a[1].transpose(-1, -2)
            if name == "trim_attention":
                return bool(takes.fits(*map(node, a)))
            if name == "fuse_sigmoid":
                out = graph.call_function(torch.matmul, (node(scores), node(a[2])))
                out.meta["example_value"] = scores @ a[2]
                return bool(takes.fits(out, *map(node, a)))
            x = torch.empty(77, 70, dtype=torch.half, device="cuda")
            out = graph.call_function(torch.matmul, (node(x), node(a[far])))
            out.meta["example_value"] = x @ a[far]
            return takes.product(out) is not None

    for far in range(3):
        assert taken(far, 40) and taken(far, last)
        assert not taken(far, last + 1)
