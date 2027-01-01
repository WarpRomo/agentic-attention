"""The translation for the NPU, checked with NumPy. It needs neither an NPU nor OpenVINO."""

import numpy as np
import pytest
from tinygrad import Tensor

import npu
import programs

NUMPY = {"f16": "f2", "f32": "f4", "i32": "i4", "boolean": "?"}
SAME_NAME = "add subtract multiply divide maximum less equal not_equal exp log sqrt sin negative"
SAME_NAME += " logical_and logical_or logical_xor"


qkv, recurrent = programs.qkv, programs.recurrent
TINY = {  # small enough for tinygrad's device that is written in plain Python
    "normal": (programs.normal, qkv(6, 2, 4)),
    "causal": (programs.causal, qkv(7, 3, 4)),
    "sliding-window": (programs.sliding_window, qkv(9, 1, 4)),
    "grouped-query": (programs.grouped_query, qkv(6, 4, 4, kv_heads=2)),
    "linear": (programs.linear, qkv(6, 2, 4)),
    "joined": (programs.joined, qkv(6, 2, 4)),
    "one-token": (programs.normal, qkv(1, 2, 4)),
    "gated-deltanet-3": (programs.gated_deltanet, recurrent(2, 2, 3, 6, 4)),
    "gated-deltanet-1": (programs.gated_deltanet, recurrent(1, 2, 1, 6, 4)),
}


def work_out(steps, outs, args):
    """What OpenVINO should make of these steps."""
    made, args = [], iter(args)
    for name, reads, more in steps:
        x = [made[i] for i in reads]
        if name == "parameter":
            made.append(next(args))
            assert list(made[-1].shape) == more[0]
        elif name == "constant":
            made.append(np.array(more[0], NUMPY[more[1]]))
        elif name == "convert":
            made.append(x[0].astype(NUMPY[more[0]]))
        elif name == "reshape":
            made.append(x[0].reshape(more[0]))
        elif name == "transpose":
            made.append(x[0].transpose(more[0]))
        elif name == "broadcast":
            made.append(np.broadcast_to(x[0], more[0]))
        elif name == "select":
            made.append(np.where(*x))
        elif name == "concat":
            made.append(np.concatenate(x))
        elif name == "softmax":
            up = np.exp(x[0] - x[0].max(more[0], keepdims=True))
            made.append(up / up.sum(more[0], keepdims=True))
        elif name == "matmul":
            made.append(x[0] @ x[1])
        elif name == "pad":
            made.append(np.pad(x[0], list(zip(*more[:2], strict=True))))
        elif name in ("reduce_sum", "reduce_max"):
            how = np.sum if name == "reduce_sum" else np.max
            made.append(how(x[0], axis=tuple(more[0])))
        elif name == "slice":
            cut = [slice(None)] * x[0].ndim
            for begin, end, step, axis in zip(*more, strict=True):
                cut[axis] = slice(begin, end, step)
            made.append(x[0][tuple(cut)])
        else:
            assert name in SAME_NAME.split(), name
            made.append(getattr(np, name)(*x))
    return [made[i] for i in outs]


@pytest.mark.parametrize("name", TINY)
def test_the_steps_give_the_right_answer(name):
    fn, shapes = TINY[name]
    args = programs.inputs(shapes)
    found = work_out(*npu.translate(fn, args), [a.numpy() for a in args])
    for ours, exact in zip(found, npu.tuple_of(fn(*(a.float() for a in args))), strict=True):
        assert ours.shape == exact.shape
        assert np.abs(ours - exact).max() < 0.02 * np.abs(exact).max()


def test_attention_becomes_matrix_multiplies():
    fn, shapes = TINY["normal"]
    steps, _ = npu.translate(fn, programs.inputs(shapes))
    assert [s[0] for s in steps].count("matmul") == 2


def test_gated_deltanet_reads_its_memory_with_matrix_multiplies():
    fn, shapes = TINY["gated-deltanet-3"]
    steps, _ = npu.translate(fn, programs.inputs(shapes))
    # Two for each token, to compare and to read. Two more for the lengths of q and k.
    assert [s[0] for s in steps].count("matmul") == 2 * 3 + 2


def test_a_pass_can_ask_for_an_operation_of_openvino():
    from tinygrad import Tensor
    from tinygrad.uop.ops import Ops, UOp

    def fn(x):
        half = (x * 0.5).uop
        return Tensor(UOp(Ops.NATIVE, src=(half, half), arg=("softmax", 1))) + 1

    args = programs.inputs([(5, 7)])
    steps, outs = npu.translate(fn, args)
    assert [s[0] for s in steps].count("softmax") == 1
    exact = (args[0].float() * 0.5).softmax(1) + 1
    assert np.abs(work_out(steps, outs, [args[0].numpy()])[0] - exact.numpy()).max() < 0.01


def test_every_chip_has_a_chart(tmp_path):
    import charts
    import improve

    total = dict(tokens=0, tokens_exact=True, tries=0, tries_accepted=0, rounds=0)
    for chip in improve.CHIPS:
        run = dict(chip=chip, rounds=[], speed_at_start=1.0, model=dict(model=None), total=total)
        charts.loop(run, tmp_path / f"{chip}.svg")
        assert "<svg" in (tmp_path / f"{chip}.svg").read_text(encoding="utf-8")


def test_a_pass_may_read_the_memory_under_an_input():
    x = programs.inputs([(2, 3)])[0]
    assert x.uop.op is npu.Ops.RESHAPE
    steps, outs = npu.translate(lambda x: Tensor(x.uop.src[0]) * 2, [x])
    found = work_out(steps, outs, [x.numpy()])[0]
    assert np.array_equal(found, x.numpy().ravel() * 2)


def test_a_program_that_only_translates_without_the_passes_is_wrong(monkeypatch, capsys):
    """It was once skipped, like a program that never translates, and that hid a wrong pass."""
    import checks

    class Runner:
        def __call__(self, steps, outs, args):
            return work_out(steps, outs, args), 0.0

    class Bad:
        CHIPS = ("NPU",)

        def graph(tensors):
            return npu.UOp.sink(*(u.bitcast(npu.dtypes.int16) for u in tensors.src))

    one = "one", programs.normal, lambda _: programs.inputs(qkv(6, 2, 4)), False
    monkeypatch.setattr(checks, "everything", lambda *_: [one])
    monkeypatch.setattr(npu, "LAYERS", [])
    npu.check(Runner(), [])
    assert "0 wrong" in capsys.readouterr().out
    npu.check(Runner(), [Bad])
    said = capsys.readouterr().out
    assert "1 wrong" in said and "only with the passes" in said and "SKIP" not in said


def test_it_says_whose_fault_a_wrong_answer_is():
    fn, shapes = TINY["normal"]
    args = programs.inputs(shapes)
    job, given = npu.translate(fn, args), [a.numpy() for a in args]

    def cpu(steps, outs, args):
        return work_out(steps, outs, args), None

    right = npu.as_row(cpu(*job, given)[0])
    assert "the formula is right" in npu.whose_fault(cpu, job, given, right, right)
    other = right + 1
    assert "operations themselves are wrong" in npu.whose_fault(cpu, job, given, other, other)
