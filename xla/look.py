"""Look at one check or program with a set of passes, without handing them in.

    python xla/look.py <passes> "words from a check's name"

It checks the answers of up to three checks with these words in their name and prints whatever the
passes print. For the first one it also shows the program before and after the passes, and every
step that XLA makes of it, with its code and a quick time. improve.py runs this for an agent.
"""

import re
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
import checks  # noqa: E402  (first, because it picks the chip)
import compiler  # noqa: E402
import measure  # noqa: E402
from parts import PlainCrashed  # noqa: E402

MOST = 3  # checks per look


def words_of(text):
    return re.sub(r"[,()]", " ", text.lower()).split()


def named(words):
    words = words_of(words)
    if words[:2] == ["random", "program"] and words[2:3] and words[2].isdigit():
        name, fn, make, noisy = checks.random_program(int(words[2]))
        return [(f"random program {words[2]} ({name})", fn, make, noisy)]
    found = []
    for check in checks.everything(checks.suite_of(), 0):
        there = iter(words_of(check[0]))
        if all(w in there for w in words):  # in this order, with others in between
            found.append(check)
    return found


def graphs(fn, args, passes):
    """The program that the passes get, and what they make of it."""
    seen = []

    class First:
        CHIPS, __name__ = (checks.programs.CHIP,), "first"

        @staticmethod
        def graph(program):
            seen.append(program.text().split("ENTRY", 1)[1])

    class Last(First):
        __name__ = "last"

    compiler.change(fn, [First, *passes, Last], True, args, {})
    return f"The program:\n{seen[0]}\n\nWith the passes:\n{seen[1]}\n"


def kernels(fn, args, passes):
    text = []
    for s in measure.steps_of(measure.compiled(fn, args, passes), args):
        by = ", ".join(s["passes"]) or "no pass"
        text.append(f"\n-- {s['name']}: {s['ms']:.3f} ms, by {by}\n{s['code']}")
    return "\n".join(text)


def main():
    passes, words = compiler.saved(sys.argv[1]), sys.argv[2]
    np.seterr(invalid="ignore")
    found = named(words)
    print(f"{len(found)} checks have these words in their name.")
    for i, (name, fn, make, noisy) in enumerate(found[:MOST]):
        print(f"\n== {name}")
        try:
            print(checks.compare(fn, make, passes, noisy) or "right")
            if i == 0:
                print(graphs(fn, make(0), passes))
                print(kernels(fn, make(0), passes))
        except PlainCrashed as problem:
            print(f"It crashes without passes too, so it doesn't count: {problem}")
        except Exception as problem:  # noqa: BLE001, that's what we came to see
            steps = list(traceback.walk_tb(problem.__traceback__))[-8:]
            print(f"{type(problem).__name__}: {str(problem)[-1500:]}\nIt went through:")
            print(
                "\n".join(
                    f"  {f.f_code.co_filename}:{line} {f.f_code.co_name}" for f, line in steps
                )
            )
    if len(found) > MOST:
        print("\nNot looked at:", "; ".join(x[0] for x in found[MOST : MOST + 20]))


if __name__ == "__main__":
    main()
