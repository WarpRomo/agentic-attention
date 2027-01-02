"""JAX with our passes. Runs on the CPU, and is skipped without JAX."""

import os
import sys
import types
import warnings
from pathlib import Path

import numpy as np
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
    with pytest.warns(UserWarning, match="leave it alone"):
        assert same(compiler.jit(causal)(*x), causal(*x))
    assert compiler.fired == []


def test_a_python_number_and_an_array_get_their_own_programs():
    """A plain number takes the type of what it meets, and an array of the same type doesn't.
    NumPy's numbers don't either, though Python takes some of them for its own."""

    def program(q, k, v, scale):
        return causal(q, k, v) * scale

    args = [x.astype("float16") for x in inputs()]
    for numbers in ((2.0, jnp.float32(2)), (np.float64(2), 2.0), (2, np.float32(2))):
        fast = compiler.jit(program)
        for number in numbers * 2:
            assert fast(*args, number).dtype == jax.jit(program)(*args, number).dtype
    assert compiler.fired  # the last one got compiled with a pass


def test_a_changed_setting_of_jax_gets_its_own_program():
    fast, args = compiler.jit(lambda *x: causal(*x) * jnp.arange(3.0).sum()), inputs()
    first = fast(*args).dtype
    with jax.enable_x64(True):
        assert (first, fast(*args).dtype) == ("float32", "float64")


def test_what_our_way_in_cannot_do_is_left_to_plain_jax():
    args, fast = inputs(), compiler.jit(causal)
    with pytest.warns(UserWarning, match="jvp"):
        found = jax.jvp(fast, args, args)
    assert all(map(same, found, jax.jvp(causal, args, args)))

    def outer(q, k, v):  # the inner function takes q from the outer one
        return compiler.jit(lambda k, v: causal(q, k, v))(k, v)

    with pytest.warns(UserWarning):
        assert same(jax.jit(outer)(*args), causal(*args))


def test_passes_do_nothing_under_vmap_and_say_so():
    args = [jnp.stack([x, 2 * x]) for x in inputs()]
    fast = compiler.jit(causal, strict=True)
    with pytest.warns(UserWarning, match="vmap"):
        out = jax.vmap(fast)(*args)
    right = jax.vmap(causal)(*args)
    assert same(out, right) and same(compiler.jit(jax.vmap(causal))(*args), right)


def test_gradients_work():
    args, fast = inputs(), compiler.jit(causal)
    found, right = (jax.grad(lambda *a, f=f: f(*a).sum())(*args) for f in (fast, causal))
    assert jnp.allclose(found, right, atol=1e-2)


def test_programs_that_call_python_come_through():
    seen = []

    def program(x):
        jax.debug.callback(lambda y: seen.append(float(y)), x.sum())
        return jax.pure_callback(lambda y: 2 * y, x, x)

    with pytest.warns(UserWarning, match="leave it alone"):
        out = compiler.jit(program)(jnp.ones(4))
    jax.effects_barrier()
    assert same(out, 2 * jnp.ones(4)) and seen == [4.0]


def test_numbers_on_another_chip_stay_with_plain_jax(monkeypatch):
    monkeypatch.setattr(compiler, "on_this_chip", lambda x: False)
    monkeypatch.setattr(compiler, "change", None)
    assert same(compiler.jit(causal)(*inputs()), causal(*inputs()))
