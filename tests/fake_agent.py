"""Stands in for an agent, so the loop can be tested without one: python fake_agent.py <plan>

The plan is a file with one line per session, each a list of moves. Moves with a number hand in
passes that are that many times faster. The checks and timings are made up too, from the text of the
passes, unless REAL is set.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import improve
import models

HERE = Path(__file__).resolve().parent.parent
folder, plan = Path.cwd(), Path((sys.argv + [""])[1])


def say(**line):
    print(json.dumps(line), flush=True)


def spend(number, tokens):
    usage = dict(input_tokens=0, output_tokens=1, cache_creation_input_tokens=tokens)
    message = dict(id=f"m{number}", usage=usage | dict(cache_read_input_tokens=10 * tokens))
    for _ in range(2):  # Claude Code repeats a message's count for each tool it calls
        say(type="assistant", message=message)


def fake_checks(chip, passes, seed, enough=None):
    wrong = "BROKEN" in "".join(p.read_text() for p in Path(passes).glob("*.py"))
    return 200, ["causal: off by 3"] * wrong


def speed(passes):
    lines = "".join(p.read_text() for p in Path(passes).glob("*.py")).splitlines()
    return max([1.0] + [float(x.split()[-1]) for x in lines if x.startswith("# speed")])


def fake_times(chip, after, before, *_):
    return {"causal": dict(plain=20.0, before=20 / speed(before), after=20 / speed(after))}, None


def fake_model(device, name, chunk, passes):
    """Our passes only speed up reading, and chunks of 32 never compile. The ones that are 1.7x as
    fast are bad at other sizes."""
    if chunk == 32:
        return "not compiled after 120 seconds"
    ms, fast = 1024 / chunk**0.5, speed(passes) if passes else 0.5
    code = dict(read=str(fast), short="same", write="same")
    times = dict(read=ms / fast, short=50.0, write=32.0)
    if name == models.GUARD and passes and speed(passes) == 1.7:
        times["write"], code["write"] = 64.0, "other"
    return dict(chunk=chunk, **times, code=code, compile_seconds=1.0)


def fake_models(device, name, jobs, *_):
    return [fake_model(device, name, *job) for job in jobs]


def hand_in():
    if os.environ.get("REAL"):
        command = [sys.executable, str(HERE / "improve.py"), "hand-in", str(folder)]
        return subprocess.run(command, check=True)
    improve.check_on, improve.time_on = fake_checks, fake_times
    models.try_sizes, improve.busy = fake_models, lambda: None
    improve.explain = lambda *_: "softmax took longer"
    improve.hand_in(folder)


def main():
    lines = plan.read_text().splitlines()
    plan.write_text("\n".join(lines[1:]))
    moves, spent = lines[0].split(), 0
    for i, move in enumerate(moves):
        spent += 1000
        spend(i, 1000)
        if move == "hang":
            time.sleep(600)
        elif move == "die":
            sys.exit("it died")
        elif move == "spend":
            spent += 10**6
            spend(f"{i}-more", 10**6)
            time.sleep(600)
        elif move == "nothing":
            improve.finish(folder, dict(accepted=False, kind="no idea", reason="Nothing."))
        elif move.startswith("copy:"):  # hand in the passes of another folder
            for old in (folder / "passes").glob("*.py"):
                old.unlink()
            for new in Path(move[5:]).glob("*.py"):
                (folder / "passes" / new.name).write_bytes(new.read_bytes())
            (folder / "idea.txt").write_text(f"Use {Path(move[5:]).name}.")
            hand_in()
        else:
            text = 'CHIPS = ("CL", "CUDA")\n'
            text += "# BROKEN\n" if move == "broken" else f"# speed {move}\n"
            (folder / "passes" / "a.py").write_text(text)
            (folder / "idea.txt").write_text(f"Make it {move}.")
            hand_in()
    (folder / "lesson.md").write_text(f"- I did {' '.join(moves)}.\n")
    totals = dict(inputTokens=0, outputTokens=500, cacheCreationInputTokens=spent)
    model = {"fake": totals | dict(cacheReadInputTokens=10 * spent)}
    say(type="result", is_error=False, total_cost_usd=0.5, modelUsage=model)


if __name__ == "__main__":
    main()
