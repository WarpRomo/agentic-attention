"""Time our passes on JAX models that other people wrote. The plan is in docs/MODELS.md.

    DEV=CUDA python xla/others.py look results/models-picked.json out.json
    DEV=CUDA python xla/others.py time results/models-picked.json out.json --starts 5

The code is from Keras Hub, running on JAX, and the weights are the same as for PyTorch. Needs
keras, keras-hub and huggingface_hub. Works like pytorch/others.py. DEV=CPU is for the CPU.
"""

import argparse
import json
import os
import subprocess
import sys
import traceback
from functools import partial
from pathlib import Path

CHIP = os.environ.get("DEV", "CUDA")
os.environ["KERAS_BACKEND"] = "jax"
os.environ["JAX_PLATFORMS"] = "cpu" if CHIP == "CPU" else "cuda"

sys.path.append(str(Path(__file__).resolve().parent.parent))
import jax  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402

import compiler  # noqa: E402
from judging import take_turns, wrong  # noqa: E402
from measure import calls_for, run  # noqa: E402

TEXT = {"1 x 512 tokens": (1, 512), "8 x 128 tokens": (8, 128)}
PICTURES = {"1 image": 1, "8 images": 8}


def load(about, dtype):
    """(a function of weights and inputs, its weights, the model)"""
    import keras_hub
    from huggingface_hub import snapshot_download

    files = ["*.json", "*.safetensors", "*.txt", "*.model"]
    folder = snapshot_download(about["id"], revision=about["sha"], allow_patterns=files)
    model = keras_hub.models.Backbone.from_preset(folder, dtype=dtype)
    weights = [
        [v.value for v in x] for x in (model.trainable_variables, model.non_trainable_variables)
    ]

    def program(weights, x):
        return model.stateless_call(*weights, x, training=False)[0]

    return program, weights, model


def inputs(model, dtype):
    """{setting: the input}. Random tokens, nothing padded, and pictures of random numbers."""
    dice, names = np.random.default_rng(0), model.input
    if "token_ids" in (names if isinstance(names, dict) else {}):
        fill = dict(token_ids=None, padding_mask=1, segment_ids=0)
        return {
            k: {
                n: dice.integers(model.vocabulary_size, size=size, dtype=np.int32)
                if fill[n] is None
                else np.full(size, fill[n], np.int32)
                for n in names
            }
            for k, size in TEXT.items()
        }
    one = names if not isinstance(names, dict) else names.get("images", names.get("pixel_values"))
    size = [s or 224 for s in one.shape[1:]]
    found = {k: dice.standard_normal((n, *size)).astype(dtype) for k, n in PICTURES.items()}
    if isinstance(names, dict):
        found = {k: {next(n for n, v in names.items() if v is one): x} for k, x in found.items()}
    return found


def error(x, exact):
    """How far off at worst, next to the typical size of an answer."""
    x, exact = (np.asarray(jax.tree.leaves(a)[0], np.float64) for a in (x, exact))
    return float(np.abs(x - exact).max() / np.sqrt(np.square(exact).mean()))


def numbers(x):
    return np.asarray(jax.tree.leaves(x)[0], np.float32).ravel()


def look(about):
    found, exact = {}, {}
    for dtype in ("float32",) if CHIP == "CPU" else ("float32", "float16"):
        program, weights, model = load(about, dtype)
        for name, x in inputs(model, dtype).items():
            plain = jax.jit(program)(weights, x)
            if dtype == "float32":
                exact[name] = jax.tree.map(np.asarray, plain)
                if CHIP != "CPU":
                    continue
            compiler.fired.clear()
            ours = compiler.jit(program)(weights, x)
            found[name] = {
                "passes": list(compiler.fired),
                "error of jax.jit": error(plain, exact[name]),
                "error with the passes": error(ours, exact[name]),
                "wrong": wrong(*(numbers(a) for a in (ours, plain, exact[name]))),
            }
    return found


def measure(about, settings):
    """{setting: {version: ms}} for one fresh start"""
    found = {}
    program, weights, model = load(about, "float32" if CHIP == "CPU" else "float16")
    for name, x in inputs(model, "float32" if CHIP == "CPU" else "float16").items():
        if name not in settings:
            continue
        args, versions = (weights, jax.device_put(x)), {}
        versions["jax.jit"] = jax.jit(program).lower(*args).compile()  # Keras decides by itself
        for how in ("with the passes", "with the passes, again"):  # the same twice shows the noise
            versions[how] = compiler.jit(program)
            versions[how](*args)
        for word, switch in (("with", "enable"), ("without", "disable")):
            getattr(keras.config, f"{switch}_flash_attention")()
            other = jax.jit(lambda w, x: program(w, x))  # a new function, so JAX reads it again
            versions[f"jax.jit, {word} fast attention"] = other.lower(*args).compile()
        calls = calls_for(versions["jax.jit"], args)
        runs = {(k, 0): partial(run, v, args, calls) for k, v in versions.items()}
        found[name] = take_turns(runs, list(versions), 1, 1.5, 25)[0]
    return found


def in_a_process(*words):
    """Run one model by itself, so nothing is left over from the one before."""
    wait = os.environ.get("RUN_WITH", "").split()
    command = [*wait, sys.executable, __file__, "one", *words]
    done = subprocess.run(command, capture_output=True, text=True)
    last = (done.stdout.strip().splitlines() or [""])[-1]
    return json.loads(last) if last.startswith("{") else dict(failed=done.stderr[-1500:])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["look", "time", "one"])
    parser.add_argument("picked")
    parser.add_argument("out")
    parser.add_argument("more", nargs="*")
    parser.add_argument("--starts", type=int, default=5)
    a = parser.parse_args()
    if a.what == "one":  # picked: the model, more: the settings to time
        about = json.loads(a.picked)
        try:
            print(json.dumps(measure(about, a.more) if a.more else look(about)))
        except Exception:
            traceback.print_exc()
            raise SystemExit(1) from None
        return
    out = Path(a.out)
    found = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    picked = json.loads(Path(a.picked).read_text(encoding="utf-8"))
    models = [m for task, x in picked.items() if task != "date" for m in x["picked"]]

    def save():
        out.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")

    if a.what == "look":
        for m in models:
            if m["id"] not in found:
                found[m["id"]] = dict(**m, settings=in_a_process(json.dumps(m), CHIP))
                save()
                print(m["id"], json.dumps(found[m["id"]]["settings"])[-600:], flush=True)
        return
    todo = [(m, start) for start in range(a.starts) for m in models]
    for i in np.random.permutation(len(todo)):
        m, start = todo[i]
        here = found[m["id"]]
        settings = [k for k, s in here["settings"].items() if k != "failed" and s["passes"]]
        if settings and str(start) not in here.setdefault("starts", {}):
            here["starts"][str(start)] = in_a_process(json.dumps(m), CHIP, *settings)
            save()
            print(m["id"], start, json.dumps(here["starts"][str(start)])[-600:], flush=True)


if __name__ == "__main__":
    main()
