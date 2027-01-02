"""Time our passes on models that other people wrote. The plan is in docs/MODELS.md.

    python pytorch/others.py look results/models-picked.json out.json      which passes change what
    python pytorch/others.py time results/models-picked.json out.json --starts 5

Needs transformers and timm. `look` compiles every picked model and compares its answers. `time`
times the ones that a pass changes, each start in a process of its own. It carries on where it
stopped. RUN_WITH is a command to put in front of each process, such as one that waits for the GPU.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from functools import partial
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
import compiler  # noqa: E402
from improve import undisturbed  # noqa: E402
from judging import take_turns, wrong  # noqa: E402
from measure import tuning  # noqa: E402

TEXT = {"1 x 512 tokens": (1, 512), "8 x 128 tokens": (8, 128)}
PICTURES = {"1 image": 1, "8 images": 8}
torch.set_grad_enabled(False)


def load(about, task, dtype):
    """The model as its library gives it, with a plain tensor as its answer."""
    name, sha = about["id"], about["sha"]
    if about["library"] == "timm":
        import timm

        model = timm.create_model(f"hf-hub:{name}@{sha}", pretrained=True)
        return model.to("cuda", dtype).eval(), model.pretrained_cfg["input_size"]
    import transformers as t

    kind = dict(zip(("text-generation", "fill-mask", "image-classification"), LOADERS, strict=True))
    maker = getattr(t, kind.get(task, "AutoModel"))
    model = maker.from_pretrained(name, revision=sha, dtype=dtype, use_safetensors=True)
    size = getattr(model.config, "image_size", None) or 224
    size = (3, size, size) if isinstance(size, int) else (3, *size)
    return Plain(model, task).to("cuda").eval(), size


LOADERS = "AutoModelForCausalLM", "AutoModelForMaskedLM", "AutoModelForImageClassification"


class Plain(torch.nn.Module):
    """Transformers gives a dictionary. A prompt only needs the scores of its last token."""

    def __init__(self, model, task):
        super().__init__()
        self.model = model
        last = dict(use_cache=False, logits_to_keep=1) if task == "text-generation" else {}
        self.more = last | dict(return_dict=False)

    def forward(self, x):
        return self.model(x, **self.more)[0]


def inputs(task, size, model, dtype):
    """{setting: the input}. Random tokens, and pictures of random numbers."""
    dice = torch.Generator("cuda").manual_seed(0)
    if task in ("text-generation", "fill-mask"):
        words = model.model.config.get_text_config().vocab_size
        return {k: torch.randint(words, v, device="cuda", generator=dice) for k, v in TEXT.items()}
    return {
        k: torch.randn(n, *size, device="cuda", generator=dice).to(dtype)
        for k, n in PICTURES.items()
    }


def error(x, exact):
    """How far off at worst, next to the typical size of an answer."""
    return float((x.float() - exact).abs().max() / exact.square().mean().sqrt())


def numbers(x):
    return x.float().cpu().numpy().ravel()


def fresh(program):
    torch._dynamo.reset()
    return program


def look(about, task):
    found = {}
    for dtype in (torch.float, torch.half):
        model, size = load(about, task, dtype)
        for name, x in inputs(task, size, model, dtype).items():
            here = found.setdefault(name, {})
            if dtype == torch.float:
                here["exact"] = model(x).float()
                continue
            exact = here.pop("exact")
            plain = fresh(torch.compile(model))(x)
            here["error of torch.compile"] = error(plain, exact)
            compiler.fired.clear()
            ours = fresh(compiler.compile(model, compiler.saved()))(x)
            here["passes"], here["error with the passes"] = list(compiler.fired), error(ours, exact)
            here["the same answer"] = bool(torch.equal(ours, plain))
            here["wrong"] = wrong(*(numbers(a) for a in (ours, plain, exact)))
        del model
    return found


def run(program, x):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    program(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - begin) * 1000


def ways(model):
    """{version: the model compiled that way}"""
    found = {
        "as it is": model,
        "torch.compile": torch.compile(model),
        "with the passes": compiler.compile(model, compiler.saved()),
        # the same once more shows the noise
        "with the passes, again": compiler.compile(model, compiler.saved()),
    }
    for mode, options in tuning().items():  # these compile for longer
        mode = mode.replace("tuned", "max-autotune")
        found[f"torch.compile, {mode}"] = torch.compile(model, options=options)
        found[f"with the passes, {mode}"] = compiler.compile(
            model, compiler.saved(), options=options
        )
    return found


def measure(about, task, settings):
    """{setting: {version: ms}} for one fresh start"""
    found, seconds = {}, {}
    model, size = load(about, task, torch.half)
    for name, x in inputs(task, size, model, torch.half).items():
        if name not in settings:
            continue
        torch._dynamo.reset()
        versions = ways(model)
        runs, first = {}, seconds.setdefault(name, {})
        for version in np.random.permutation(list(versions)):
            program = versions[version := str(version)]
            begin = time.perf_counter()
            program(x)
            first[version] = round(time.perf_counter() - begin, 2)
            runs[version, 0] = partial(run, program, x)
        timing = partial(take_turns, runs, list(versions), 1, 1.5, 25)
        found[name] = undisturbed(timing, "CUDA")[0]
    return found | {"seconds for the first call, with compiling": seconds}


def in_a_process(*words, file=__file__):
    """Run one model by itself, so nothing is left over from the one before."""
    wait = os.environ.get("RUN_WITH", "").split()
    command = [*wait, sys.executable, file, "one", *words]
    with tempfile.TemporaryDirectory() as cache:  # nothing compiled or tuned in an earlier start
        env = os.environ | {"TORCHINDUCTOR_CACHE_DIR": cache}
        done = subprocess.run(command, capture_output=True, text=True, env=env)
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
    if a.what == "one":  # picked: the model, out: its task, more: the settings to time
        about, settings = json.loads(a.picked), a.more
        try:
            print(json.dumps(measure(about, a.out, settings) if settings else look(about, a.out)))
        except Exception:
            traceback.print_exc()
            raise SystemExit(1) from None
        return
    out = Path(a.out)
    found = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    picked = json.loads(Path(a.picked).read_text(encoding="utf-8"))
    tasks = [(task, m) for task, x in picked.items() if task != "date" for m in x["picked"]]

    def save():
        out.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")

    if a.what == "look":
        for task, m in tasks:
            if m["id"] not in found:
                found[m["id"]] = dict(task=task, **m, settings=in_a_process(json.dumps(m), task))
                save()
                print(m["id"], json.dumps(found[m["id"]]["settings"])[:600], flush=True)
        return
    todo = [(task, m, start) for start in range(a.starts) for task, m in tasks]
    for i in np.random.permutation(len(todo)):
        task, m, start = todo[i]
        here = found[m["id"]]
        settings = [k for k, s in here["settings"].items() if k != "failed" and s["passes"]]
        if settings and str(start) not in here.setdefault("starts", {}):
            here["starts"][str(start)] = in_a_process(json.dumps(m), task, *settings)
            save()
            print(m["id"], start, json.dumps(here["starts"][str(start)])[:600], flush=True)


if __name__ == "__main__":
    main()
