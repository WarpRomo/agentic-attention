"""python -m pytest tests          the first part needs no GPU

The second part runs only with DEV=CL or DEV=CUDA set, on a machine with that chip.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
CHIP = os.environ.get("DEV")
if CHIP not in ("CL", "CUDA"):
    os.environ["DEV"] = "CPU:LLVM"  # needs no compiler installed

import compiler  # noqa: E402
import improve  # noqa: E402
import measure  # noqa: E402
import programs  # noqa: E402

needs_gpu = pytest.mark.skipif(CHIP not in ("CL", "CUDA"), reason="set DEV=CL or DEV=CUDA")


# ---- no GPU


def test_every_pass_explains_itself_and_names_its_chips():
    for p in compiler.saved():
        assert p.__doc__ and set(p.CHIPS) <= {"CL", "CUDA"}, p.__name__


def test_passes_leave_other_chips_alone():
    if CHIP:
        pytest.skip("only on the CPU")
    fn, shapes = programs.SMALL["causal"]
    compiler.fired.clear()
    assert measure.check(fn, shapes, compiler.saved())["right"]
    assert not any(compiler.fired.values())


def test_tinygrad_is_put_back_afterwards():
    from tinygrad import codegen

    before = codegen.get_kernel_graph, codegen.apply_opts, codegen.memory_coalescing
    with pytest.raises(ZeroDivisionError), compiler.use(compiler.saved()):
        1 / 0  # noqa: B018
    assert before == (codegen.get_kernel_graph, codegen.apply_opts, codegen.memory_coalescing)


def handoff(tmp_path, tries=3):
    folder = tmp_path / "handoff-01"
    for name in ("passes", "before"):
        (folder / name).mkdir(parents=True)
        (folder / name / "a.py").write_text('CHIPS = ("CL",)\n')
    (folder / "job.json").write_text(json.dumps(dict(tries=tries, hears_back=True)))
    return folder


def test_an_unchanged_hand_in_is_sent_back(tmp_path):
    record = improve.judge(handoff(tmp_path))
    assert not record["accepted"] and "No pass was added" in record["reason"]


@pytest.mark.parametrize(
    "after, accepted", [(5.0, True), (9.9, False), (12.0, False)], ids=["faster", "same", "slower"]
)
def test_only_a_real_gain_is_accepted(tmp_path, monkeypatch, after, accepted):
    folder = handoff(tmp_path)
    (folder / "passes" / "a.py").write_text('CHIPS = ("CL",)  # changed\n')
    times = "RESULT " + json.dumps({"x": dict(plain=20.0, before=10.0, after=after)})

    class Done:
        stdout, stderr = times, ""

    monkeypatch.setattr(improve.subprocess, "run", lambda *a, **k: Done)
    assert improve.judge(folder)["accepted"] is accepted


@pytest.mark.parametrize("second, accepted", [(9.0, True), (11.0, False)], ids=["fine", "slower"])
def test_a_close_call_is_timed_again_and_that_counts(tmp_path, monkeypatch, second, accepted):
    folder = handoff(tmp_path)
    (folder / "passes" / "a.py").write_text('CHIPS = ("CL",)  # changed\n')
    timings = iter([10.4, second])  # the first one is 0.96x, just under the limit

    def time_on(*_):
        return {"x": dict(plain=20.0, before=10.0, after=next(timings))}, None

    monkeypatch.setattr(improve, "time_on", time_on)
    record = improve.judge(folder)
    assert record["accepted"] is accepted and record["first_timing"]


# ---- GPU


def test_the_graph_hook_runs_even_after_something_was_compiled():
    from tinygrad import Tensor

    (Tensor.ones(4).contiguous() + 1).realize()
    seen = []

    class Watch:
        __name__, CHIPS = "watch", ["CPU", "CL", "CUDA"]

        @staticmethod
        def graph(tensors):
            seen.append(tensors)

    with compiler.use([Watch]):
        (Tensor.ones(5).contiguous() + 2).realize()
    assert seen


@needs_gpu
@pytest.mark.parametrize("name", programs.SMALL)
@pytest.mark.parametrize("dtype", [programs.dtypes.half, programs.dtypes.float], ids=["16", "32"])
def test_small_programs_are_right(name, dtype):
    fn, shapes = programs.SMALL[name]
    assert measure.check(fn, shapes, compiler.saved(), dtype)["right"]


@needs_gpu
@pytest.mark.parametrize("kind", ["normal", "large", "huge", "infinity", "nan", "zeros"])
@pytest.mark.parametrize("name", programs.EDGES)
def test_extreme_inputs_match_plain_tinygrad(name, kind):
    from evaluate import nasty

    fn, shapes = programs.EDGES[name]
    assert nasty(fn, shapes, compiler.saved(), kind)


# Harder cases for passes that replace the whole attention, not just a loop.


def attend(q, k, v, mask=None):
    scores = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    if mask is not None:
        scores = mask.where(scores, -float("inf")) if mask.dtype.name == "bool" else scores + mask
    return scores.softmax(-1) @ v


def attention_inputs(batch=1, queries=64, keys=64):
    from tinygrad import Tensor

    Tensor.manual_seed(1)
    shapes = [(batch, 2, queries, 32), (batch, 2, keys, 32), (batch, 2, keys, 32)]
    return [Tensor.randn(*s).cast(programs.dtypes.half).realize() for s in shapes]


def same(fn, args):
    import numpy as np

    plain = measure.answer(fn, args)
    compiler.fired.clear()
    with compiler.use(compiler.saved()):
        ours = measure.answer(fn, args)
    if CHIP == "CUDA":  # otherwise this wouldn't test anything
        assert any("one_kernel" in names for names in compiler.fired.values())
    return np.allclose(plain, ours, atol=0.01)


@needs_gpu
@pytest.mark.parametrize(
    "sizes",
    [(3, 64, 64), (1, 64, 48), (1, 16, 16), (2, 48, 80), (2, 61, 125), (1, 250, 101)],
    ids=lambda s: "x".join(map(str, s)),
)
def test_batches_and_uneven_key_counts(sizes):
    assert same(attend, attention_inputs(*sizes))


@needs_gpu
@pytest.mark.parametrize("kind", ["yes or no", "added", "per batch and head"])
def test_masks_read_from_memory(kind):
    from tinygrad import Tensor

    q, k, v = attention_inputs(batch=2)
    if kind == "added":
        mask = Tensor.randn(64, 64).cast(programs.dtypes.half).realize()
    else:
        shape = (2, 2, 64, 64) if kind == "per batch and head" else (64, 64)
        mask = ((Tensor.rand(*shape) > 0.5) | Tensor.eye(64, dtype=programs.dtypes.bool)).realize()
    assert same(attend, [q, k, v, mask])


@needs_gpu
def test_a_mask_that_was_partly_changed():
    """Passes know what Tensor.ones holds, but not after someone wrote into it."""
    from tinygrad import Tensor

    def fn(q, k, v):
        mask = Tensor.ones(64, 64, dtype=programs.dtypes.bool).contiguous()
        mask[:, 8:24] = False
        return attend(q, k, v, mask.tril())

    assert same(fn, attention_inputs())


@needs_gpu
def test_writing_the_answer_over_the_queries():
    import numpy as np

    q, k, v = attention_inputs()
    plain = measure.answer(attend, [q, k, v])
    with compiler.use(compiler.saved()):
        q.assign(attend(q, k, v)).realize()
    assert np.allclose(plain, q.float().numpy().ravel(), atol=0.01)


@needs_gpu
@pytest.mark.parametrize("bad", [float("inf"), float("nan")], ids=["infinity", "nan"])
@pytest.mark.parametrize(
    "name", ["causal-256", "sliding-window-320", "all-masked", "causal-301", "all-masked-250"]
)
def test_a_bad_value_spoils_the_same_answers_even_when_masked(name, bad):
    """0 * infinity is NaN, so skipping masked work could hide a bad value."""
    import numpy as np
    from tinygrad import Tensor

    fn, shapes = programs.EDGES[name]
    values = [np.random.default_rng(i).normal(size=s).astype("f2") for i, s in enumerate(shapes)]
    values[2][0, 0, -5, 3] = bad  # near the end, so most rows mask it
    args = [Tensor(v).realize() for v in values]
    plain = measure.answer(fn, args)
    with compiler.use(compiler.saved()):
        ours = measure.answer(fn, args)
    fine = np.isfinite(plain)
    assert np.isnan(plain).any() and np.array_equal(plain[~fine], ours[~fine], equal_nan=True)
    # For the rest, ours may be about as far from the 32-bit answer as plain tinygrad is.
    exact = measure.answer(fn, [x.float().realize() for x in args])
    error, plain_error = (np.abs(x - exact)[fine].max() for x in (ours, plain))
    assert error <= 1.5 * plain_error + 1e-3


STOCK = """
import json
import tinygrad.tensor as tensor  # nothing of ours is loaded, except the attention itself
import programs
from tinygrad.uop.ops import Ops

names, compile_linear = [], tensor.compile_linear
def watch(*args, **kwargs):
    done = compile_linear(*args, **kwargs)
    names.extend(u.arg.function_name for u in done.toposort(enter_calls=True)
                 if u.op is Ops.SINK and hasattr(u.arg, "function_name"))
    return done
fn, shapes = programs.SMALL["causal-384"]
args = programs.inputs(shapes)
tensor.compile_linear = watch
fn(*args).realize()
print(json.dumps(sorted(set(names))))
"""
OURS = """
import json
import compiler, measure, programs
steps = measure.steps(*programs.SMALL["causal-384"], compiler.saved(), launches=1)
print(json.dumps(sorted({s["name"] for s in steps})))
"""


@needs_gpu
@pytest.mark.parametrize("first", ["plain", "ours"])
def test_the_cache_on_disk_never_mixes_plain_kernels_with_ours(tmp_path, first):
    """tinygrad saves finished work on disk by default. Every run here is a new process."""

    def kernels(script, cache):
        env = os.environ | {"CACHELEVEL": "2", "CACHEDB": str(tmp_path / cache)}
        command = [sys.executable, "-c", script]
        done = subprocess.run(command, cwd=HERE, env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout.splitlines()[-1])

    # What each one makes when nobody else has touched the cache.
    plain, ours = kernels(STOCK, "plain.db"), kernels(OURS, "ours.db")
    assert plain and ours and plain != ours
    order = [(STOCK, plain), (OURS, ours)]
    for script, expected in (order if first == "plain" else order[::-1]) * 2:
        assert kernels(script, "shared.db") == expected
