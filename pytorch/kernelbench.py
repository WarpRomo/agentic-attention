"""Time our passes on KernelBench's problems with attention. The plan is in docs/MODELS.md.

    git clone https://github.com/ScalingIntelligence/KernelBench
    python pytorch/kernelbench.py look KernelBench out.json     which passes change what
    python pytorch/kernelbench.py time KernelBench out.json     five starts of what they change

It takes every problem whose code has the word softmax or attention, in 32 bits as KernelBench gives
it, and in 16 bits. Otherwise it works like others.py.
"""

import importlib.util
import json
import re
import sys
import time
import traceback
from functools import partial
from pathlib import Path

import numpy as np
import others
import torch

import compiler
from improve import undisturbed
from judging import take_turns, wrong

BITS = {"32 bits": torch.float, "16 bits": torch.half}


def problems(folder):
    files = sorted(Path(folder).glob("**/level*/*.py"))
    return [p for p in files if re.search("softmax|attention", p.read_text(encoding="utf-8"), re.I)]


def load(path, dtype):
    """(the model, its inputs), with KernelBench's own sizes and a fixed seed"""
    spec = importlib.util.spec_from_file_location("problem", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(0)
    model = module.Model(*module.get_init_inputs()).to("cuda", dtype).eval()
    args = [x.to("cuda", dtype if x.is_floating_point() else None) for x in module.get_inputs()]
    return model, args


def first(answer):
    return answer if isinstance(answer, torch.Tensor) else answer[0]


def look(path):
    found = {}
    for name, dtype in BITS.items():
        model, args = load(path, dtype)
        exact = model.double()(*[x.double() if x.is_floating_point() else x for x in args])
        exact = first(exact).cpu()
        model, args = load(path, dtype)
        plain = first(others.fresh(torch.compile(model))(*args)).cpu()
        compiler.fired.clear()
        ours = first(others.fresh(compiler.compile(model))(*args)).cpu()
        found[name] = {
            "passes": list(compiler.fired),
            "error of torch.compile": others.error(plain, exact),
            "error with the passes": others.error(ours, exact),
            "wrong": wrong(*(others.numbers(a) for a in (ours, plain, exact))),
        }
    return found


def measure(path, settings):
    """{setting: {version: ms}} for one fresh start"""
    found, seconds = {}, {}
    more = dict(options=torch._inductor.list_mode_options("max-autotune"))
    for name in settings:
        model, args = load(path, BITS[name])
        torch._dynamo.reset()
        versions = {
            "as it is": model,
            "torch.compile": torch.compile(model),
            "torch.compile, max-autotune": torch.compile(model, **more),
            "with the passes": compiler.compile(model),
            "with the passes, max-autotune": compiler.compile(model, **more),
        }
        runs, first = {}, seconds.setdefault(name, {})
        for version in np.random.permutation(list(versions)):
            program = versions[version := str(version)]
            begin = time.perf_counter()
            program(*args)
            first[version] = round(time.perf_counter() - begin, 2)
            runs[version, 0] = partial(others.run, lambda x, program=program: program(*x), args)
        timing = partial(take_turns, runs, list(versions), 1, 1.5, 25)
        found[name] = undisturbed(timing, "CUDA")[0]
    return found | {"seconds for the first call, with compiling": seconds}


def main():
    what, folder, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    if what == "one":
        try:
            print(json.dumps(measure(folder, sys.argv[4:]) if sys.argv[4:] else look(folder)))
        except Exception:
            traceback.print_exc()
            raise SystemExit(1) from None
        return
    found = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    paths = {f"{p.parent.name}/{p.stem}": p for p in problems(folder)}
    todo = [(name, str(start)) for start in range(5 if what == "time" else 1) for name in paths]
    for i in np.random.permutation(len(todo)) if what == "time" else range(len(todo)):
        name, start = todo[i]
        here = found.setdefault(name, {})
        if what == "look" and "settings" not in here:
            new = here["settings"] = others.in_a_process(str(paths[name]), "-", file=__file__)
        elif what == "time" and start not in here.setdefault("starts", {}):
            settings = [k for k, s in here["settings"].items() if k != "failed" and s["passes"]]
            if not settings:
                continue
            new = others.in_a_process(str(paths[name]), "-", *settings, file=__file__)
            here["starts"][start] = new
        else:
            continue
        out.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
        print(name, start, json.dumps(new)[-600:], flush=True)


if __name__ == "__main__":
    main()
