"""Pick the open numbers of a pass by trying them, without an agent.

    python tune.py --chip nvidia --pass even_sizes MOST=1.1,1.25,1.5 LONG=128,256,512
    python tune.py --chip nvidia --pass two_halves --model qwen3.5-0.8b FEWEST=16,32,64

An agent, or a person, decides which numbers are open and which values make sense: a line like
`BUSY = 256` in the pass. Here they are tried one at a time, the others staying at the best so far.
Only the practice programs are timed (or one family of them, or a model), never the held-out ones.
The best of many settings looks better than it is, because of timing noise. So the winner is only a
suggestion: it goes into a new folder, and `improve.py` judges it like any other change, with fresh
starts and all checks. A number may never be one that keeps the answers right.

The idea is Magellan's (arXiv 2601.21096): a language model writes the logic, a search the numbers.
"""

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import improve

HERE = Path(__file__).resolve().parent
WORTH = 1.01  # a setting has to be this much faster than the best so far, or it's probably noise


def value_of(text, name):
    found = re.search(rf"^{name} = ([^#\n]+?)\s*(#.*)?$", text, re.M)
    if not found:
        raise SystemExit(f"The pass has no line that starts with `{name} = `.")
    return found[1]


def with_value(text, name, value):
    value_of(text, name)
    return re.sub(rf"^({name} = )[^#\n]+?(\s*(#.*)?)$", rf"\g<1>{value}\g<2>", text, flags=re.M)


def variant(passes, name, text, to):
    """A copy of all passes, with new text for one of them."""
    shutil.copytree(passes, to, ignore=shutil.ignore_patterns("__*"))
    (Path(to) / f"{name}.py").write_text(text, encoding="utf-8")
    return Path(to)


def score_programs(chip, family):
    def score(new, old):
        """(average gain, slowest gain, the details)"""
        times, problem = improve.time_on(chip, new, old, family)
        if times is None:
            return 0, 0, problem.splitlines()[-1][:200] if problem else "failed"
        gains = improve.gains(times)
        counts = improve.gains(improve.counted(times))
        return improve.average(counts), min(gains.values()), gains

    return score


def score_model(chip, model):
    """Reading in chunks of every size, because a prompt is rarely as long as the largest one."""
    import models

    def score(new, old):
        gains = {}
        for chunk in models.CHUNKS:
            ms = [models.try_size(chip, model, chunk, p) for p in (old, new)]
            if bad := [x for x in ms if isinstance(x, str)]:
                return 0, 0, bad[0]
            same = ms[0]["code"] == ms[1]["code"]  # then any difference is noise
            gains[f"read, {chunk} at once"] = 1 if same else ms[0]["read"] / ms[1]["read"]
        return improve.average(gains), min(gains.values()), gains

    return score


def tune(passes, name, options, score):
    """Returns (text of the pass with the best numbers, every setting that was tried)."""
    first = best = (Path(passes) / f"{name}.py").read_text(encoding="utf-8")
    top, tried = 1, []
    with tempfile.TemporaryDirectory() as space:
        old = variant(passes, name, first, Path(space) / "old")
        for number, values in options.items():
            start = best
            for value in values:
                if value == value_of(start, number):
                    continue
                text = with_value(start, number, value)
                new = variant(passes, name, text, Path(space) / f"new-{len(tried)}")
                with improve.gpu():  # let go in between, so others get a turn
                    average, slowest, details = score(new, old)
                tried.append(dict(number=number, value=value, average=round(average, 4)))
                tried[-1] |= dict(slowest=round(slowest, 4), details=details)
                print(f"{number} = {value}: {average:.3f}x, slowest {slowest:.3f}x", flush=True)
                if average > top * WORTH and slowest >= improve.SLOWEST:
                    top, best = average, text
    return best, tried


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("options", nargs="+", metavar="NAME=1,2,3")
    parser.add_argument("--chip", choices=["intel", "nvidia"], required=True)
    parser.add_argument("--pass", dest="name", required=True, help="a file in the passes folder")
    parser.add_argument("--passes", type=Path, default=HERE / "passes")
    parser.add_argument("--family", help="programs that count, see FAMILIES in programs.py")
    parser.add_argument("--model", help="time this language model instead, see models.py")
    parser.add_argument("--output", type=Path, default=HERE / "work" / "tuned")
    a = parser.parse_args()
    options = {k: v.split(",") for k, v in (x.split("=", 1) for x in a.options)}
    chip = {"intel": "CL", "nvidia": "CUDA"}[a.chip]
    score = score_model(chip, a.model) if a.model else score_programs(chip, a.family)
    best, tried = tune(a.passes, a.name, options, score)
    shutil.rmtree(a.output, ignore_errors=True)
    variant(a.passes, a.name, best, a.output / "passes")
    log = dict(chip=chip, name=a.name, model=a.model, family=a.family, tried=tried)
    log["best"] = {k: value_of(best, k) for k in options}
    (a.output / "tuned.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"Best: {log['best']}, after {len(tried)} settings. It isn't judged yet: {a.output}")


if __name__ == "__main__":
    main()
