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

import checks  # noqa: E402
import compiler  # noqa: E402
import improve  # noqa: E402
import measure  # noqa: E402
import parts  # noqa: E402
import programs  # noqa: E402

needs_gpu = pytest.mark.skipif(CHIP not in ("CL", "CUDA"), reason="set DEV=CL or DEV=CUDA")


# ---- no GPU


def test_every_pass_explains_itself_and_names_its_chips():
    for p in compiler.saved():
        assert p.__doc__ and set(p.CHIPS) <= set(improve.CHIPS), p.__name__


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


@pytest.fixture(autouse=True)
def answers_are_right(monkeypatch):
    """Most tests here are about timing, so they skip the real checks."""
    monkeypatch.setattr(improve, "check_on", lambda *_: (200, []))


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
def test_a_close_call_gets_more_starts_and_the_middle_counts(
    tmp_path, monkeypatch, second, accepted
):
    folder = handoff(tmp_path)
    (folder / "passes" / "a.py").write_text('CHIPS = ("CL",)  # changed\n')
    timings = iter([10.4] + [second] * improve.MORE)  # first 0.96x, just under the limit

    def time_on(*_):
        return {"x": dict(plain=20.0, before=10.0, after=next(timings))}, None

    monkeypatch.setattr(improve, "time_on", time_on)
    record = improve.judge(folder)
    assert record["accepted"] is accepted and len(record["starts"]["CL"]) == 1 + improve.MORE


def test_only_the_family_counts_but_nothing_else_may_get_slower(tmp_path, monkeypatch):
    folder = handoff(tmp_path)
    (folder / "job.json").write_text(json.dumps(dict(tries=3, hears_back=True, family="recurrent")))
    (folder / "passes" / "a.py").write_text('CHIPS = ("CL",)  # changed\n')
    for other, kind in ((10.0, "accepted"), (12.0, "slower")):
        asked, times = (
            [],
            dict(
                memory=dict(plain=20.0, before=10.0, after=5.0, counts=True),
                causal=dict(plain=20.0, before=10.0, after=other, counts=False),
            ),
        )

        def time_on(*given, asked=asked, times=times):
            asked.append(given[-1])
            return times, None

        monkeypatch.setattr(improve, "time_on", time_on)
        record = improve.judge(folder)
        assert record["kind"] == kind and set(asked) == {"recurrent"}
        if kind == "accepted":
            assert record["speedup"] == {"CL": 2.0}  # and not the average with causal


def test_a_change_is_checked_on_every_chip_that_uses_its_code(tmp_path, monkeypatch):
    folder = handoff(tmp_path)
    for name in ("passes", "before"):
        (folder / name / "helper.py").write_text('CHIPS = ("CUDA",)\n')
        (folder / name / "user.py").write_text('CHIPS = ("CL",)  # loads helper.py\n')
    (folder / "passes" / "helper.py").write_text('CHIPS = ("CUDA",)  # changed\n')
    seen = []
    monkeypatch.setattr(improve, "check_on", lambda chip, *_: (seen.append(chip), []))
    monkeypatch.setattr(improve, "time_on", lambda *_: (None, "not timed here"))
    monkeypatch.setattr(improve, "too_close", lambda *_: False)
    improve.judge(folder)
    assert sorted(seen) == ["CL", "CUDA"]


def test_a_program_that_writes_gets_its_own_copy():
    """Plain tinygrad runs first. If it filled the table, nobody would see that ours didn't."""

    sizes = programs.cache(1, 2, 2, 1, 4, 8)
    args = programs.inputs(sizes)
    filled = lambda *a: (a[3][:, :, 1:2].assign(a[1]), a[3])[1]  # noqa: E731
    filled.writes = True
    before = args[3].numpy().copy()
    assert (measure.answer(filled, args) != before.ravel()).any()
    assert (args[3].numpy() == before).all()


def test_a_wrong_answer_is_sent_back_before_any_timing(tmp_path, monkeypatch):
    folder = handoff(tmp_path)
    (folder / "passes" / "a.py").write_text('CHIPS = ("CL",)  # changed\n')
    monkeypatch.setattr(improve, "check_on", lambda *_: (200, ["causal: off by 3"]))
    monkeypatch.setattr(improve, "time_on", lambda *_: pytest.fail("it was timed"))
    record = improve.judge(folder)
    assert not record["accepted"] and "causal: off by 3" in record["reason"]


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize(
    "ours, plain, exact, right",
    [
        (1.0, 1.0, 1.0, True),
        (1.2, 1.0, 1.0, False),
        (NAN, 1.0, 1.0, False),
        (1.0, NAN, 1.0, True),  # plain tinygrad overflowed, and ours is the exact answer
        (5.0, NAN, 1.0, False),
        (1.0, NAN, NAN, False),  # hides a NaN
        (INF, NAN, NAN, False),
        (INF, NAN, INF, True),
        (-INF, INF, INF, False),
    ],
)
def test_what_counts_as_right(ours, plain, exact, right):
    import numpy as np

    values = [np.array([1.0, x, 2.0]) for x in (ours, plain, exact)]
    assert (checks.wrong(*values) is None) is right


def test_nan_is_only_as_bad_as_the_number_it_replaces():
    import numpy as np

    right = np.ones(1000, "f4")
    ours, close, far = right.copy(), right.copy(), right.copy()
    ours[3], close[3], far[3] = NAN, 1.1, 9
    assert "nan" in checks.wrong(ours, close, right)
    assert checks.wrong(ours, far, right) is None
    ours[4] = NAN  # here plain tinygrad is right
    assert "1 of 1000" in checks.wrong(ours, far, right)


def test_a_crash_of_plain_tinygrad_is_nobodys_fault(monkeypatch, capsys):
    def crashes(*_):
        raise RuntimeError("no such kernel")

    monkeypatch.setattr(checks, "answer", crashes)
    monkeypatch.setattr(checks, "everything", lambda *_: [("one", None, lambda _: [], False)])
    assert not list(checks.run({}, []))
    assert "SKIPPED  one: it crashes without passes too" in capsys.readouterr().out


FULL_MEMORY = """
import sys; sys.path.append({here!r})
import parts

def compare(name, make, noisy):
    if name == "never" or name == "only alone" and not any(x == "--name" for x in sys.argv):
        raise parts.PlainCrashed("no memory")
    return "off by 3" if name == "wrong" else None

def run(passes, held_out, randoms, seed, part, parts_):
    yield from parts.one_part([(n, n, None, False) for n in {names}], compare, part, parts_)

parts.command_line("", run, "it")
"""


@pytest.mark.parametrize(
    "names, known, expect",
    [
        (["one", "two"], (), (2, [], [], [])),
        (["one", "only alone"], (), (2, [], [], [])),
        (["one", "never"], (), (1, [], [], ["never"])),
        (["one", "never"], ("never",), (1, [], ["never"], [])),
        (["never", "wrong", "only alone"], (), (2, ["wrong: off by 3"], [], ["never"])),
    ],
)
def test_a_check_that_did_not_run_gets_one_more_chance_alone(tmp_path, names, known, expect):
    script = tmp_path / "checks.py"
    script.write_text(FULL_MEMORY.format(here=str(Path(parts.__file__).parent), names=names))
    about = dict(randoms=1, seed=0, parts=2, known=known)
    assert parts.in_parallel(str(script), "CPU", tmp_path, **about) == expect


def test_a_hand_in_waits_if_one_check_could_not_run(tmp_path, monkeypatch):
    """Even one. It costs no try, but only twice, so an agent can't wait forever."""
    found = parts.Checked(200, [], ["known"], ["causal"])
    monkeypatch.setattr(improve, "check_on", lambda *_: found)
    work = handoff(tmp_path)
    (work / "passes" / "a.py").write_text('CHIPS = ("CL",)  # changed\n')
    before = json.loads((work / "job.json").read_text())["tries"]
    for more in (1, 2, 2):
        record = improve.judge(work)
        assert not record["accepted"] and record["kind"] == "waits" and "causal" in record["reason"]
        assert json.loads((work / "job.json").read_text())["tries"] == before + more
    assert record["checks"]["skipped"] == {"CL": ["known"]}
    assert record["checks"]["waiting"] == {"CL": ["causal"]}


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


CHECKS = {name: check for name, *check in checks.everything(programs.SMALL, randoms=40)}


@needs_gpu
@pytest.mark.parametrize("name", CHECKS)
def test_answers_are_right(name):
    fn, make, noisy = CHECKS[name]
    try:
        assert checks.compare(fn, make, compiler.saved(), noisy) is None
    except checks.PlainCrashed as problem:
        pytest.skip(f"plain tinygrad crashes too: {problem}")


# Random program 91009: with these numbers, plain tinygrad is off by up to 6.6 and ours by 3.0, both
# only from rounding. Draw 41 failed when plain tinygrad's answer counted as the exact one.
HUGE, DRAWS = 91009, range(38, 46)


@needs_gpu
@pytest.mark.skipif(CHIP != "CUDA", reason="the Intel GPU has no 64-bit numbers")
def test_rounding_in_32_bits_is_no_fault():
    _, fn, make, _ = checks.random_program(HUGE)
    assert checks.judge(fn, make, compiler.saved(), DRAWS) is not None
    assert checks.judge(fn, make, compiler.saved(), DRAWS, exact_bits=64) is None


@needs_gpu
@pytest.mark.skipif(CHIP != "CUDA", reason="the Intel GPU has no 64-bit numbers")
@pytest.mark.parametrize("fault", [0.5, float("nan")])
def test_a_small_fault_cant_hide_behind_rounding(monkeypatch, fault):
    """One of 294,912 numbers is wrong, by less than plain tinygrad is sometimes off itself."""
    import contextlib

    from tinygrad import Tensor

    _, fn, make, _ = checks.random_program(HUGE)
    plain, ours = compiler.use, []

    @contextlib.contextmanager
    def use(*args, **kwargs):
        ours.append(True)
        with plain(*args, **kwargs):
            yield
        ours.pop()

    def program(*args):
        out = fn(*args)
        return (
            (Tensor.arange(out.numel()).reshape(out.shape) == 777).where(out + fault, out)
            if ours
            else out
        )

    monkeypatch.setattr(compiler, "use", use)
    assert checks.judge(program, make, compiler.saved(), DRAWS, exact_bits=64) is not None


@needs_gpu
@pytest.mark.skipif(CHIP != "CUDA", reason="one_kernel is for NVIDIA")
@pytest.mark.parametrize("name", [n for n in CHECKS if n.startswith("mask from memory")])
def test_the_checks_reach_the_whole_attention_kernel(name):
    """Otherwise the checks on masks and uneven sizes wouldn't test it."""
    fn, make, _ = CHECKS[name]
    compiler.fired.clear()
    with compiler.use(compiler.saved()):
        measure.answer(fn, make(0))
    assert any("one_kernel" in names for names in compiler.fired.values())


@needs_gpu
def test_same_code_means_the_same_kernels_and_sizes():
    fn, shapes = programs.SMALL["causal-384"]
    ours = compiler.saved()
    assert measure.same_code(fn, shapes, ours, ours)
    assert not measure.same_code(fn, shapes, ours, [])
    sizes = [measure.steps(fn, [s] * 3, [], launches=1)[0]["lanes"] for s in shapes[:1]]
    longer = [(*shapes[0][:2], 2 * shapes[0][2], shapes[0][3])] * 3
    assert sizes[0] and sizes[0] != measure.steps(fn, longer, [], launches=1)[0]["lanes"]


@needs_gpu
def test_a_pass_that_crashes_is_skipped_but_not_in_the_checks():
    class Crash:
        CHIPS = ("CL", "CUDA")

        @staticmethod
        def graph(tensors):
            raise ValueError("on purpose")

    fn, make, _ = CHECKS["causal, 16 bits"]
    with pytest.warns(UserWarning, match="Crash crashed and was skipped"), compiler.use([Crash]):
        ours = measure.answer(fn, make(0))
    assert (ours == measure.answer(fn, make(0))).all()
    with pytest.raises(ValueError, match="on purpose"):
        checks.compare(fn, make, [Crash])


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
