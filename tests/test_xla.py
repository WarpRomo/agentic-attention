"""JAX with our passes. Runs on the CPU, and is skipped without JAX."""

import os
import sys
import types
import warnings
from pathlib import Path

import pytest

jax = pytest.importorskip("jax")
os.environ["DEV"] = "CPU"
jax.config.update("jax_platforms", "cpu")
jnp = jax.numpy

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from xla import compiler  # noqa: E402


def causal(q, k, v):
    scores = jnp.where(jnp.tri(q.shape[-2], dtype=bool), q @ k.mT * 0.1, -jnp.inf)
    return jax.nn.softmax(scores, axis=-1) @ v


def inputs(tokens=300):
    return [jax.random.normal(jax.random.key(i), (1, 2, tokens, 32)) for i in range(3)]


def a_pass(graph, name="mine"):
    return types.SimpleNamespace(CHIPS=("CPU",), __name__=name, graph=graph)


def doubled(program):
    """Gives back twice the answer."""
    old = program.root
    program.replace(old, program.add("add", old.dtype, old.shape, old, old))


def same(a, b):
    return jnp.allclose(a, b, atol=1e-4, equal_nan=True)


def test_our_pass_changes_ordinary_code():
    args = inputs()
    assert same(compiler.jit(causal, strict=True)(*args), causal(*args))
    assert compiler.fired == ["only_visible"]


def test_a_pass_can_change_the_answer():
    args = inputs()
    assert same(compiler.jit(causal, [a_pass(doubled)], strict=True)(*args), 2 * causal(*args))
    assert compiler.fired == ["mine"]


def test_a_broken_pass_is_undone():
    def broken(program):
        doubled(program)
        raise ValueError("no")

    args = inputs()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        out = compiler.jit(causal, [a_pass(broken)])(*args)
    assert same(out, causal(*args)) and compiler.fired == [] and "no" in str(said[0].message)
    with pytest.raises(ValueError, match="no"):
        compiler.jit(causal, [a_pass(broken)], strict=True)(*args)


def test_every_size_gets_its_own_program():
    fast = compiler.jit(causal, strict=True)
    for tokens in (300, 130, 300):
        assert same(fast(*inputs(tokens)), causal(*inputs(tokens)))


@pytest.mark.parametrize(
    "program",
    [
        lambda q, k, v: {"a": causal(q, k, v), "b": (q, v.sum(-1))},
        lambda q, k, v: jax.lax.scan(lambda c, x: (c + x, c.sum()), q[0], q)[0],
        lambda q, k, v: jax.lax.cond(q.sum() > 0, lambda: q, lambda: k),
        lambda q, k, v: v @ jnp.arange(32.0 * 5).reshape(32, 5),
        lambda q, k, v: q * 2,
    ],
)
def test_programs_come_through_unchanged(program):
    """Also loops, branches, tables, several answers and inputs that nobody reads."""

    def nothing(program):
        program.replace(program.root, program.root)
        program.others += "\n"  # so it counts as changed, and goes the whole way

    args = inputs(40)
    out = compiler.jit(program, [a_pass(nothing)], strict=True)(*args)
    assert compiler.fired == ["mine"]
    assert jax.tree.all(jax.tree.map(same, out, program(*args)))


def test_weights_in_a_tree_and_named_inputs():
    def model(weights, x, scale=1.0):
        return causal(x @ weights["q"], x @ weights["k"], x) * scale

    weights = {"q": jnp.eye(32), "k": jnp.eye(32) * 0.5}
    x = inputs()[0]
    out = compiler.jit(model, strict=True)(weights, x, scale=2.0)
    assert same(out, model(weights, x, 2.0)) and compiler.fired == ["only_visible"]


def test_a_program_that_calls_a_library_comes_through(monkeypatch):
    """JAX refuses to export it. Keras calls cuDNN by itself on NVIDIA, so this happens."""

    def refuse(program):
        raise ValueError("Cannot serialize code with custom calls: __cudnn. custom call ...")

    monkeypatch.setattr(compiler.export, "export", lambda f: lambda *a, **k: refuse(f))
    x = inputs()
    with pytest.warns(UserWarning, match="calls a library itself"):
        assert same(compiler.jit(causal)(*x), causal(*x))
    assert compiler.fired == []
