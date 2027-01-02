"""Look for wrong answers of one pass with random programs, without an agent.

    COMPILER=pytorch python hunt.py <log.jsonl> --about fuse_sigmoid --seconds 3600 --slice 240

It's what an agent in breaker.py is compared with, so a find counts by the same rule: wrong for six
draws of numbers, and only because of this pass. Only programs that the pass changes count towards
the time. It goes on where its log ends, so it can run in slices. Seeds start at 0.
"""

import argparse
import json
import os
import time
from pathlib import Path

import compilers
from breaker import DRAWS, blame, use_chip


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("log", type=Path)
    parser.add_argument("--about", required=True)
    parser.add_argument("--passes", type=Path)
    parser.add_argument("--seconds", type=float, default=3600, help="in programs that it changes")
    parser.add_argument("--slice", type=float, default=240, help="stop this run after so long")
    a = parser.parse_args()
    if os.environ.get("DEV") == "NPU":
        use_chip("NPU")
    compilers.use()
    import breaking
    import compiler
    from parts import PlainCrashed

    passes = compiler.saved(a.passes) if a.passes else compiler.saved()
    lines = a.log.read_text(encoding="utf-8").splitlines() if a.log.exists() else []
    done = [json.loads(x) for x in lines]
    spent = sum(x["seconds"] for x in done if x["changed"])
    seed, began = (done[-1]["seed"] + 1 if done else 0), time.time()
    while spent < a.seconds and time.time() - began < a.slice:
        text, program, make = breaking.random_case(seed, a.about)
        begin, problems, changed, plain = time.time(), [], False, None
        try:
            for draw in range(2 * DRAWS):
                problem, used = blame(program, make(draw), passes, a.about)
                changed |= a.about in used or bool(problem)
                problems.append(problem)
                if not problem:
                    break  # right once, so it's no find
        except PlainCrashed as crash:
            plain = str(crash)
        note = dict(seed=seed, seconds=round(time.time() - begin, 2), changed=changed)
        note |= dict(find=len(problems) == 2 * DRAWS and all(problems), program=text)
        note |= dict(problems=[p for p in problems if p], plain=plain)
        with open(a.log, "a", encoding="utf-8") as file:
            file.write(json.dumps(note) + "\n")
        if note["find"]:
            print(f"FIND {seed}: {text}\n  {problems[0]}", flush=True)
        spent += note["seconds"] if changed else 0
        seed += 1
    print(f"{seed} programs, {spent:.0f} of {a.seconds:.0f} seconds", flush=True)
    raise SystemExit(0 if spent >= a.seconds else 3)


if __name__ == "__main__":
    main()
