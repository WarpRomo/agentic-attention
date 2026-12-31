"""Builds and runs lists of OpenVINO operations. npu.py starts it: python npu_runner.py <device>

It reads one job per line and answers with one line. The numbers go through files.
"""

import json
import os
import statistics
import sys
import time

import numpy as np
import openvino as ov
from openvino import opset13

NUMPY = {"f16": np.float16, "f32": np.float32, "boolean": np.bool_, "i32": np.int32}


def build(steps, outs, weights=None):
    """weights: a file with the numbers that never change, by name."""
    made, parameters = [], []
    kept = np.load(weights) if weights else {}
    for name, reads, more in steps:
        if name == "parameter":
            made.append(opset13.parameter(more[0], NUMPY[more[1]]))
            parameters.append(made[-1])
        elif name == "weight":
            made.append(opset13.constant(kept[more[0]]))
        elif name == "constant":
            made.append(opset13.constant(np.array(more[0], NUMPY[more[1]])))
        elif name == "convert":
            made.append(opset13.convert(made[reads[0]], more[0]))
        elif name == "concat":
            made.append(opset13.concat([made[i] for i in reads], 0))
        else:
            more = [np.array(x, np.int64) if isinstance(x, list) else x for x in more]
            made.append(getattr(opset13, name)(*(made[i] for i in reads), *more))
    return ov.Model([opset13.result(made[i]) for i in outs], parameters)


KEPT = 4  # programs that stay ready, so that versions can take turns
TURN = 50  # ms. In shorter turns, the time it takes the computer to wake up counts too much


def compiled(core, device, model, profile):
    """The NPU has two compilers: OpenVINO's own, which is newer, and the driver's. Some programs
    only compile with the second."""
    extra = {"PERF_COUNT": True} if profile else {}
    if device != "NPU":
        return core.compile_model(model, device, extra)
    try:
        return core.compile_model(model, device, extra | {"NPU_COMPILER_TYPE": "PLUGIN"})
    except RuntimeError:
        return core.compile_model(model, device, extra | {"NPU_COMPILER_TYPE": "DRIVER"})


def run(core, device, job, ready):
    profile = job.get("profile", False)
    key = job["name"] or json.dumps([job["steps"], job["outs"], profile])
    if key not in ready:
        unnamed = [k for k in ready if k.startswith("[")]
        if not job["name"] and len(unnamed) >= KEPT:
            del ready[unnamed[0]]
        model = build(job["steps"], job["outs"], job.get("weights"))
        ready[key] = compiled(core, device, model, profile).create_infer_request()
    request = ready[key]
    with np.load(os.path.join(job["folder"], "in.npz")) as file:
        given = [ov.Tensor(file[k].copy()) for k in file.files]
    for i, x in enumerate(given):
        request.set_input_tensor(i, x)
    request.infer()
    found = [request.get_output_tensor(i).data.copy() for i in range(len(request.model_outputs))]
    np.savez(os.path.join(job["folder"], "out.npz"), *found)
    times = []
    while len(times) < job["calls"] or (times and sum(times) < TURN):
        begin = time.perf_counter()
        request.infer()
        times.append((time.perf_counter() - begin) * 1000)
    found = dict(ms=statistics.median(times) if times else None)
    if profile:
        found["operations"] = [
            dict(name=x.node_name, kind=x.node_type, ms=x.real_time.total_seconds() * 1000)
            for x in request.profiling_info
            if x.real_time.total_seconds() > 0
        ]
    return found


def main():
    # Intel's compiler prints messages of its own. They go to stderr, so that only answers go back.
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    core, device, ready = ov.Core(), sys.argv[1], {}
    for line in sys.stdin:
        try:
            answer = run(core, device, json.loads(line), ready)
        except Exception as problem:
            answer = dict(problem=f"{type(problem).__name__}: {str(problem)[-1500:]}")
        print(json.dumps(answer), file=answers, flush=True)


if __name__ == "__main__":
    main()
