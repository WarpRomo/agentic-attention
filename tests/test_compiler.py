"""python -m pytest tests          the first part needs no GPU

The second part runs only with DEV=CL or DEV=CUDA set, on a machine with that chip.
"""

import json
import os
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
