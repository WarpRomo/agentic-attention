"""Run many checks in a few processes at once. The same for every compiler.

Each compiler's checks.py says what is checked and how. This splits the checks, keeps going if one
of them crashes, and collects what is wrong.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

MANY_SKIPPED = 0.05  # with more than this share skipped, the checks as a whole don't count


class PlainCrashed(Exception):
    """This program doesn't run on this chip, even without passes. No pass is to blame."""


def one_part(checks, compare, part=1, parts=1):
    """Yields (name, what is wrong or None) for one part of the checks.

    checks: (name, program, a function that makes its inputs, is rounding noisy)"""
    for i, (name, *check) in enumerate(checks):
        if i % parts == part - 1:
            print(f"NOW    {name}", flush=True)  # so we know which one it was if this gets stuck
            try:
                yield name, compare(*check)
            except PlainCrashed as problem:
                print(f"SKIPPED  {name}: it crashes without passes too: {problem}", flush=True)
            except Exception as problem:  # noqa: BLE001, a pass broke the compiler or the GPU code
                said = str(problem)
                said = said if len(said) < 500 else f"{said[:250]} ... {said[-250:]}"
                text = f"{type(problem).__name__}{where(problem)}: {said}"
                yield name, f"it crashed with {text}"


def where(problem):
    """The last line of a pass that a crash went through, if any."""
    steps = traceback.walk_tb(problem.__traceback__)
    ours = [(f, line) for f, line in steps if isinstance(f.f_globals.get("CHIPS"), tuple)]
    return f" in {Path(ours[-1][0].f_code.co_filename).name}, line {ours[-1][1]}" if ours else ""


def so_far(output):
    """What a process wrote into a file up to now. A seek would also move the place it writes to."""
    return os.pread(output.fileno(), os.fstat(output.fileno()).st_size, 0).decode(errors="replace")


def in_parallel(script, device, passes, randoms, seed, parts=4, held_out=False, enough=None):
    """Every check, split over a few processes. Returns how many there were, and what is wrong.

    With enough=8 it stops once that many are wrong.
    """
    command = [sys.executable, script, "--passes", str(passes), "--random", str(randoms)]
    command += ["--seed", str(seed)] + ["--held-out"] * held_out
    env, started = os.environ | {"DEV": device}, []
    for part in range(1, parts + 1):
        # Into a file, because a full pipe would make the process wait.
        output = tempfile.TemporaryFile("w+", encoding="utf-8")  # noqa: SIM115
        process = subprocess.Popen(
            [*command, "--part", f"{part}/{parts}"], env=env, stdout=output, stderr=output
        )
        started.append((process, output))
    count, problems, end, stopped = 0, [], time.time() + 300 + 5 * randoms, False
    skipped = []
    while any(process.poll() is None for process, _ in started) and time.time() < end:
        time.sleep(0.5)
        if enough and sum(so_far(output).count("WRONG  ") for _, output in started) >= enough:
            stopped = True
            break
    for process, output in started:
        process.kill()
        process.wait()
        found = so_far(output).splitlines()
        problems += [x.removeprefix("WRONG  ") for x in found if x.startswith("WRONG  ")]
        skipped += [x for x in found if x.startswith("SKIPPED  ")]
        done = [x for x in found if x.startswith("CHECKED ")]
        if done:
            count += int(done[0].split()[1])
        elif not stopped:
            at = [x.removeprefix("NOW    ") for x in found if x.startswith("NOW    ")][-1:]
            text = "\n".join(x for x in found[-15:] if not x.startswith("NOW    "))
            problems.append(f"The checks got stuck or crashed at: {''.join(at)}\n{text}")
    if not stopped and len(skipped) > MANY_SKIPPED * (count + len(skipped)):
        text = f"{len(skipped)} checks couldn't run, also without passes, and {count} did. So this "
        problems.append(text + f"says too little. The first one: {skipped[0][9:]}")
    return count, problems


def command_line(about, run, device):
    """What `python checks.py` does. run(passes, held_out, randoms, seed, part, parts) yields
    (name, what is wrong or None)."""
    parser = argparse.ArgumentParser(
        description=about, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--passes", help="a folder of passes. Default: passes/")
    parser.add_argument("--random", type=int, default=40, help="how many random programs")
    parser.add_argument("--seed", type=int, default=0, help="the first random program's number")
    parser.add_argument("--part", default="1/1", help="2/4 does the second quarter")
    parser.add_argument("--held-out", action="store_true", help="the programs agents never get")
    a = parser.parse_args()
    np.seterr(invalid="ignore")
    part, parts = map(int, a.part.split("/"))
    count, failed = 0, 0
    for name, problem in run(a.passes, a.held_out, a.random, a.seed, part, parts):
        count, failed = count + 1, failed + bool(problem)
        if problem:
            print(f"WRONG  {name}: {problem}", flush=True)
    print(f"CHECKED {count} on {device}, {failed} wrong")
    raise SystemExit(failed > 0)
