"""Evaluate the compiler on one chip, and write everything to results/<chip>.json.

    python evaluate.py --chip intel --quick              about a minute: a few programs, no saving
    python evaluate.py --chip intel                      everything, on the practice programs
    python evaluate.py --chip intel --torch <python>     adds PyTorch, from its own environment
    python evaluate.py --chip intel --held-out           the programs agents never saw. Run it last.
    python evaluate.py --chip nvidia --model qwen3.5-0.8b --before history/8-repair --held-out
                                                         a whole language model, before and after
    python evaluate.py --chip nvidia --model qwen3.5-0.8b --only history
                                                         the same model after every round
    python evaluate.py --chip nvidia --model qwen3.5-0.8b --only prompts [--weights <file.gguf>]
                                                   prompts of all lengths, also with real weights
                                                   (add --llama <folder> to time llama.cpp too)

correct   everything in checks.py: all types, odd sizes, masks, bad inputs and 200 random programs
fast      wall-clock time next to plain tinygrad, its BEAM search and PyTorch
lean      lines per pass, and what is lost when it's switched off
beam      tinygrad's own search, with --only beam. It can take an hour
history   every saved version of the passes, timed again in the same way
"""

import argparse
import contextlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEVICES = {"intel": "CL", "nvidia": "CUDA"}
TORCH = {"intel": "xpu", "nvidia": "cuda"}


# ---- correct


def correct(chip, folder, held_out=False, quick=False):
    """Everything in checks.py, with more random programs than a hand-in gets."""
    import checks

    randoms = 10 if quick else 200
    known = checks.CANT_RUN.get(DEVICES[chip], ())
    count, wrong, skipped, waiting = checks.in_parallel(
        DEVICES[chip], folder, randoms, 0, 6, held_out, known=known
    )
    print(f"{count - len(wrong)} of {count} checks right. {' '.join(wrong)}")
    print(f"{len(skipped)} can't run on this chip, and {len(waiting)} didn't for another reason")
    skips = dict(skipped=skipped, waiting=waiting)
    return dict(checks=count, random_programs=randoms, wrong=wrong) | skips


# ---- fast


def fast(suite, ways, copies=3):
    """Median wall-clock ms per program and way. A way is (passes, BEAM width).

    suite: {name: (function, shapes of its inputs, or the inputs themselves)}
    """
    import gc

    from tinygrad import Device, Tensor, TinyJit
    from tinygrad.helpers import Context

    import compiler
    import programs
    from torch_times import alternate

    device, results = Device[Device.DEFAULT], {}
    for name, (fn, shapes) in suite.items():
        gc.collect()
        device.allocator.free_cache()
        args = shapes if isinstance(shapes[0], Tensor) else programs.inputs(shapes)
        runs, compiling = {}, {}
        for way, (passes, beam) in ways.items():
            search = Context(BEAM=beam) if beam else contextlib.nullcontext()
            with compiler.use(passes), search:
                for copy in range(copies):  # each with its own memory, see measure.py
                    begin, jitted = time.time(), TinyJit(fn)
                    for _ in range(3):
                        jitted(*args)
                    device.synchronize()
                    compiling.setdefault(way, round(time.time() - begin, 2))

                    def call(jitted=jitted, args=args):
                        jitted(*args)
                        device.synchronize()

                    runs[way, copy] = call
        ms = alternate(runs)
        middle = {w: statistics.median(ms[w, c] for c in range(copies)) for w in ways}
        results[name] = {w: round(t, 4) for w, t in middle.items()}
        results[name]["compile_seconds"] = compiling
        results[name]["spread"] = {  # the fastest and slowest of the copies
            w: [round(f(ms[w, c] for c in range(copies)), 4) for f in (min, max)] for w in ways
        }
        print(f"{name:26}" + "".join(f"  {w} {t:.3f}" for w, t in middle.items()), flush=True)
        runs.clear()
    return results


def torch_times(python, chip, held_out):
    command = [python, str(HERE / "torch_times.py"), TORCH[chip]] + ["--held-out"] * held_out
    done = subprocess.run(command, cwd=HERE, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"PyTorch failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.splitlines()[-1])


# ---- lean


def lean(suite, folder):
    """How much slower each program gets when a pass is switched off."""
    from tinygrad import Device

    import compiler
    import measure
    from improve import average, lines

    passes, table = compiler.saved(folder), {}
    for p in [p for p in passes if Device.DEFAULT in p.CHIPS]:
        # Passes that build on this one go off with it.
        off = {p.__name__} | {q.__name__ for q in passes if p.__name__ in getattr(q, "NEEDS", [])}
        both = {"without": [q for q in passes if q.__name__ not in off], "with": passes}
        gain = {n: round(measure.measure(*suite[n], both)[1]["with"], 3) for n in suite}
        count = len(Path(p.__file__).read_text(encoding="utf-8").splitlines())
        table[p.__name__] = dict(
            lines=count, average=round(average(gain), 3), gain=gain, off=sorted(off)
        )
        print(
            f"{p.__name__:16}{count:4} lines  {table[p.__name__]['average']:.2f}x  {gain}",
            flush=True,
        )
    return dict(lines=lines(folder), passes=table)


# ---- how the compiler grew

# These passes recognise attention itself (a softmax, or its mask). The others are rules for loops.
ABOUT_ATTENTION = {"one_kernel", "skip_masked", "even_sizes"}


def history(suite, folder):
    """Every saved version, and the last one without the passes that know about attention."""
    import compiler
    from improve import lines

    found = {}
    for version in sorted((HERE / "history").iterdir()):
        print(version.name, flush=True)
        times = fast(suite, {"plain": ([], 0), "ours": (compiler.saved(version), 0)})
        found[version.name] = dict(lines=lines(version), ms=times)
    rules = [p for p in compiler.saved(folder) if p.__name__ not in ABOUT_ATTENTION]
    count = sum(len(Path(p.__file__).read_text(encoding="utf-8").splitlines()) for p in rules)
    print("loop rules only", flush=True)
    times = fast(suite, {"plain": ([], 0), "ours": (rules, 0)})
    return found | {"loop rules only": dict(lines=count, ms=times)}


# ---- all of it


# ---- whole language models


def models_too(chip, name, passes, before, held_out):
    """Tokens per second, and with held_out also the models and recurrences agents never saw."""
    import compiler
    import improve
    import models

    ways = {"plain": None, "before": before.resolve(), "ours": passes.resolve()}
    result = {"models": {}}
    for one in [name] + ["qwen3.5-4b-4-layers"] * held_out:
        default = models.try_size(DEVICES[chip], one, 1, None)  # tinygrad's own choice: 1 at a time
        ms, problem, sizes, _ = models.compare(DEVICES[chip], one, ways)
        found = dict(problem=problem, sizes=sizes, default_ms=default)
        if ms:
            found |= dict(ms=ms, tokens_per_second=models.per_second(ms))
        result["models"][one] = found
        print(one, problem or found["tokens_per_second"], flush=True)
    if held_out:
        from held_out import RECURRENT

        loaded = {way: (compiler.saved(p) if p else [], 0) for way, p in ways.items()}
        improve.wait_for_quiet()
        result["recurrent"] = fast(RECURRENT, loaded)
    return result


LENGTHS = [100, 1000]  # prompts that don't fill their last chunk


def model_history(chip, name, starts=5):
    """The model after every accepted round, at every chunk size, in several fresh starts.

    One start can be off by a few percent as a whole. So the versions run in a new random order each
    time, and we keep every result. Sizes that don't compile are only tried once.
    """
    import random

    import improve
    import models

    ways = {"plain": None} | {v.name: v for v in sorted((HERE / "history").glob("*qwen*"))}
    ways["before"] = HERE / "history" / "8-repair"
    todo = [(way, chunk) for way in ways for chunk in models.CHUNKS]
    found, failed = {way: {} for way in ways}, set()
    for start in range(starts):
        random.Random(start).shuffle(todo)
        for way, chunk in improve.in_turns(todo):
            if (way, chunk) in failed:
                continue
            one = models.try_size(DEVICES[chip], name, chunk, ways[way], LENGTHS)
            if isinstance(one, str):
                failed.add((way, chunk))
                found[way][chunk] = one
                continue
            del one["code"], one["chunk"]
            found[way].setdefault(chunk, []).append(one)
            print(start, way, chunk, round(one["read"], 1), round(one["write"], 1), flush=True)
    return found


PROMPTS = [30, 100, 300, 500, 700, 1000]  # ordinary lengths, and models.PROMPT itself


def prompts(chip, name, passes, weights, llama=None, starts=5):
    """Reading prompts of ordinary lengths, plain and with passes, in several fresh starts."""
    import random

    import improve
    import llama_times
    import models

    ways = {"plain": (16, None)} | {f"ours {c}": (c, passes.resolve()) for c in models.CHUNKS}
    if llama:
        ways |= llama_times.SETTINGS
    found, order = {way: [] for way in ways}, list(ways)
    for start in range(starts):
        random.Random(start).shuffle(order)
        for way in improve.in_turns(order):
            if way in llama_times.SETTINGS:
                about = (llama, weights, ways[way], PROMPTS)
                one = improve.undisturbed(lambda a=about: llama_times.one_start(*a))
            else:
                about = (*ways[way], PROMPTS, weights)
                one = models.try_size(DEVICES[chip], name, *about)
            if isinstance(one, str):
                raise SystemExit(f"{way}: {one}")
            one.pop("code", None)
            found[way].append(one)
            print(start, way, {n: round(ms, 1) for n, ms in one["lengths"].items()}, flush=True)
    return found


def versions(chip):
    import importlib.metadata

    found = {
        "tinygrad": importlib.metadata.version("tinygrad"),
        "python": platform.python_version(),
    }
    if chip == "nvidia":
        ask = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
        found["gpu"] = subprocess.run(ask, capture_output=True, text=True).stdout.strip()
    else:
        from tinygrad import Device

        gpu = Device["CL"]
        found["gpu"] = f"{gpu.device_name}, {gpu.driver_version}"
    return found | {"system": platform.platform()}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--chip", choices=list(DEVICES), required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--beam", type=int, default=2, help="BEAM width, for --only beam. Slow")
    parser.add_argument("--torch", metavar="PYTHON", help="a Python that has PyTorch")
    parser.add_argument("--passes", type=Path, default=HERE / "passes")
    parser.add_argument("--model", help="only this language model, see models.py")
    parser.add_argument("--weights", type=Path, help="with --only prompts: a .gguf file")
    parser.add_argument("--llama", type=Path, help="with --weights: a folder with llama.cpp")
    parser.add_argument("--before", type=Path, help="with --model: the passes to compare with")
    parser.add_argument(
        "--only", nargs="+", choices=["correct", "fast", "lean", "history", "beam", "prompts"]
    )
    a = parser.parse_args()
    os.environ["DEV"] = DEVICES[a.chip]

    import compiler
    import programs

    compiler.open_chip(a.chip)

    if a.llama and not a.weights:
        parser.error("--llama needs --weights, so that both use the same file")
    if a.model and a.only == ["prompts"]:
        part = "prompts_real_weights" if a.weights else "prompts"
        part = "prompts_with_llama_cpp" if a.llama else part
        return save(a, {part: prompts(a.chip, a.model, a.passes, a.weights, a.llama)}, [part])
    if a.model and a.only == ["history"]:
        return save(a, {"history": model_history(a.chip, a.model)}, ["history"])
    if a.model:
        about = (a.chip, a.model, a.passes, a.before or a.passes, a.held_out)
        return save(a, models_too(*about), ["models"])

    suite = programs.PRACTICE
    if a.held_out:
        from held_out import HELD_OUT as suite
    if a.quick:
        suite = {n: suite[n] for n in ("causal", "linear")}
    parts = a.only or (
        ["correct", "fast"]
        if a.quick
        else ["correct", "fast", "history"] + ["lean"] * (not a.held_out)
    )
    passes, result = compiler.saved(a.passes), {}
    if "correct" in parts:
        result["correct"] = correct(a.chip, a.passes, a.held_out, a.quick)
    if "fast" in parts:
        ways = {"plain": ([], 0), "ours": (passes, 0)}
        result["fast"] = fast(suite, ways, copies=1 if a.quick else 3)
        if a.torch:
            for name, ms in torch_times(a.torch, a.chip, a.held_out).items():
                if name in result["fast"]:
                    result["fast"][name]["torch"] = ms
    if "lean" in parts:
        result["lean"] = lean(suite, a.passes)
    if "beam" in parts:  # one program at a time, saved as it goes, because searching takes long
        ways = {"beam": ([], a.beam), "ours": (passes, 0)}
        result["beam"] = {"width": a.beam, "ms": {}}
        for name in suite:
            result["beam"]["ms"] |= fast({name: suite[name]}, ways, copies=1)
            save(a, result, parts)
    if "history" in parts:
        result["history"] = history(suite, a.passes)
    if a.quick:
        return
    save(a, result, parts)


def save(a, result, parts):
    result["versions"] = versions(a.chip)
    command = " ".join(["python", "evaluate.py", *sys.argv[1:]])
    if a.torch:
        command = command.replace(a.torch, "<python with PyTorch>")
    if a.weights:
        command = command.replace(str(a.weights), a.weights.name)
    if a.llama:
        command = command.replace(str(a.llama), "<folder with llama.cpp>")
    end = f"-{a.model}" if a.model else "-held-out" if a.held_out else ""
    path = HERE / "results" / f"{a.chip}{end}.json"
    path.parent.mkdir(exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else {}
    result["commands"] = old.get("commands", {}) | dict.fromkeys(parts, command)
    path.write_text(json.dumps(old | result, indent=1) + "\n")
    print(f"Saved to {path.relative_to(HERE)}")


if __name__ == "__main__":
    main()
