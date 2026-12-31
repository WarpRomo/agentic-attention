"""Look at one check or program with a set of passes, without handing them in.

    DEV=CUDA python look.py <passes> "words from a check's name"

It checks the answers of up to three checks with these words in their name, prints whatever the
passes print, and shows the kernels of the first one: their loops, their code, which passes changed
them and a quick time. If compiling crashes, it shows the loops at the point where it crashed.
improve.py runs this for an agent, so that it can look at a kernel instead of guessing.
"""

import re
import sys
import traceback

import numpy as np
from tinygrad import Device
from tinygrad.uop.ops import Ops

import checks
import compiler
import measure
import programs

MOST = 3  # checks per look


def loops(sink):
    """The loops of a kernel: their number, what they're for, and how often they run."""
    found = {u for u in sink.toposort() if u.op in (Ops.RANGE, Ops.SPECIAL)}
    text = []
    for u in sorted(found, key=lambda u: str(u.arg)):
        size = u.src[0]
        changes = f"{size.render()}, at most {u.vmax + 1}"  # it depends on a variable
        length = str(size.arg) if size.op is Ops.CONST else changes
        text.append(f"  {u.op.name} {u.arg}: {length}")
    return "\n".join(text)


def where_it_crashed(problem):
    """The last steps, and what was compiled just before."""
    frames = list(traceback.walk_tb(problem.__traceback__))
    text = [f"  {f.f_code.co_filename}:{line} {f.f_code.co_name}" for f, line in frames[-8:]]
    text = ["It went through:", *text, "\nCompiled just before, the latest last. tinygrad also"]
    text += ["compiles small programs that launch a kernel. Those have no lanes (SPECIAL)."]
    for sink, passes in compiler.latest:
        name = sink.arg.function_name if sink.arg else "no name"
        text.append(
            f"\n{name}, changed by {', '.join(passes) or 'no pass'}. Its loops:\n{loops(sink)}"
        )
    return "\n".join(text)


def kernels(fn, args, passes):
    """measure.steps, for a function with its own inputs."""
    text = []
    for s in measure.steps(lambda: fn(*args), [], passes, launches=10, together=True):
        by = ", ".join(s["passes"]) or "plain tinygrad"
        text.append(
            f"\n{s['name']}: {s['count']} times, about {s['ms']:.3f} ms, "
            f"lanes {s['lanes']}, by {by}\n{s['code']}"
        )
    return "\n".join(text)


def words_of(text):
    return re.sub(r"[,()]", " ", text.lower()).split()


def named(words):
    suite = programs.SMALL | programs.PRACTICE
    suite |= {f"{name} (full size)": x for name, x in programs.ALL_FAMILIES.items()}
    words = words_of(words)
    if words[:2] == ["random", "program"] and words[2:3] and words[2].isdigit():
        name, fn, make, noisy = checks.random_program(int(words[2]))
        return [(f"random program {words[2]} ({name})", fn, make, noisy)]
    found = []
    for check in checks.everything(suite, 0):
        there = iter(words_of(check[0]))
        if all(w in there for w in words):  # in this order, with others in between
            found.append(check)
    return found


def main():
    passes, words = compiler.saved(sys.argv[1]), sys.argv[2]
    np.seterr(invalid="ignore")
    found = named(words)
    print(f"{len(found)} checks have these words in their name, on {Device.DEFAULT}.")
    for i, (name, fn, make, noisy) in enumerate(found[:MOST]):
        print(f"\n== {name}")
        try:
            print(checks.compare(fn, make, passes, noisy) or "right")
            if i == 0:
                print(kernels(fn, make(0), passes))
        except checks.PlainCrashed as problem:
            print(f"Plain tinygrad crashes here too, so it doesn't count: {problem}")
        except Exception as problem:  # noqa: BLE001, that's what we came to see
            print(f"{type(problem).__name__}: {str(problem)[-600:]}\n{where_it_crashed(problem)}")
    if len(found) > MOST:
        print("\nNot looked at:", "; ".join(x[0] for x in found[MOST : MOST + 20]))


if __name__ == "__main__":
    main()
