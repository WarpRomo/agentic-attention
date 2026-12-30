"""The loop: improve the passes in rounds, without anyone watching. build.py --improve runs it.

A round picks a target, starts an agent on it, and keeps its passes if the compiler accepts them.
Broken checks come first. After that it's the step that still costs the most, next to what plain
tinygrad needs for the whole program. A target that didn't work out goes to the back.

It stops after --rounds, at --max-tokens, or after 2 rounds in a row without a gain. Everything is
in work/<run>/. If it's interrupted, run the same command again and it carries on.
"""

import collections
import contextlib
import fcntl
import filecmp
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import improve

HERE = Path(__file__).resolve().parent
PATIENCE = 2  # rounds in a row without a gain
SESSIONS = 3  # how often an interrupted agent is started again on the same round
GRACE = 600  # seconds an agent gets after the decision, to write down its lesson
POLL = 2
COUNTED = (
    "Everything the agents read for the first time or wrote: input, cache writes and output. "
    "Text they read again from the cache is listed apart, as cache_reads. "
    "Tokens spent outside the loop, for example on building it, are not included."
)
BILLED = [  # any of these makes Claude Code bill something other than the plan you signed in with
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
]


# ---- the agent


def command_for(agent, hidden=()):
    """How to start an agent. The prompt goes at the end. None means a person starts it."""
    if agent == "wait":
        return None
    if agent != "claude":
        return shlex.split(agent)
    # // starts an absolute path in Claude Code's rules.
    hide = [f"Read(/{Path(p).resolve()})" for p in (HERE / "held_out.py", *hidden)]
    tools = ["Read", "Glob", "Grep", "Edit(./**)", "Write(./**)"]
    tools.append(f"Bash(python {HERE}/improve.py *)")
    command = ["claude", "-p", "--output-format", "stream-json", "--verbose"]
    command += ["--max-budget-usd", "5", "--strict-mcp-config"]
    return [*command, "--allowedTools", *tools, "--disallowedTools", *hide, "--"]


def refuse_surprise_bills(agent, allowed):
    """Stop before an agent can bill an API account, unless the user said that's fine."""
    if allowed or agent == "wait":
        return
    more = "To use it anyway, add --allow-api-billing."
    if found := [name for name in BILLED if os.environ.get(name)]:
        raise SystemExit(f"{', '.join(found)} is set, so agents could bill an API account. {more}")
    if agent == "claude":
        if not shutil.which("claude"):
            raise SystemExit("Claude Code isn't installed here. See docs/SETUP.md.")
        done = subprocess.run(["claude", "auth", "status"], capture_output=True, text=True)
        try:
            method = json.loads(done.stdout)["authMethod"]
        except (ValueError, KeyError, TypeError):
            method = "unknown"
        if method == "none":
            raise SystemExit("Claude Code isn't signed in. Run `claude` once and sign in.")
        if method not in ("claude.ai", "oauth_token"):
            raise SystemExit(f"Claude Code's sign-in is '{method}', not a Claude plan. {more}")


def tokens_in(logs):
    """What the agents' own output says they used. known: is there a count at all? exact: did every
    session finish and give its totals? Until then the output tokens are only a lower bound."""
    total = dict(
        tokens=0,
        cache_reads=0,
        dollars_estimate=0.0,
        known=bool(logs),
        exact=bool(logs),
    )
    for log in logs:
        messages, final = {}, None
        for text in log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                line = json.loads(text)
                if line["type"] == "assistant":
                    messages[line["message"]["id"]] = line["message"]["usage"]
                elif line["type"] == "result":
                    final = line
            except (ValueError, KeyError, TypeError):
                continue  # not a line about tokens, or only half written
        used = list(messages.values())
        if final:
            total["dollars_estimate"] += final.get("total_cost_usd") or 0
            if final.get("modelUsage"):  # this one includes the agent's own helpers
                names = dict(
                    input_tokens="inputTokens",
                    output_tokens="outputTokens",
                    cache_creation_input_tokens="cacheCreationInputTokens",
                    cache_read_input_tokens="cacheReadInputTokens",
                )
                models = final["modelUsage"].values()
                used = [{k: m.get(v, 0) for k, v in names.items()} for m in models]
            elif final.get("usage"):
                used = [final["usage"]]
        total["known"] &= bool(used)
        total["exact"] &= bool(used and final)
        for u in used:
            new = ("input_tokens", "output_tokens", "cache_creation_input_tokens")
            total["tokens"] += sum(u.get(k) or 0 for k in new)
            total["cache_reads"] += u.get("cache_read_input_tokens") or 0
    return total


def sessions(folder):
    return sorted(folder.glob("agent-*.jsonl"))


def stop_agent(folder):
    """Stop this round's agent and everything it started, also one left over from a crash."""
    try:
        pid = int((folder / "agent.pid").read_text())
        with open(f"/proc/{pid}/environ", encoding="utf-8", errors="replace") as file:
            if f"HANDOFF={folder}\0" not in file.read():
                return  # the number belongs to another program by now
    except (OSError, ValueError):
        return
    for sign in (signal.SIGTERM, signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, sign)
            time.sleep(1)


def run_agent(folder, command, minutes, tokens_left):
    """Start the agent and watch it. Returns why it ended, or None if it finished by itself."""
    number = len(sessions(folder)) + 1
    prompt = (folder / "prompt.md").read_text(encoding="utf-8")
    if number > 1:
        prompt += "\nAn earlier session on this was interrupted. Its work is still in your folder, "
        prompt += "and `tries.jsonl` has the hand-ins so far. Carry on from there.\n"
    env = os.environ | {
        "HANDOFF": str(folder),
        "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",  # `python` is this one
        "BASH_DEFAULT_TIMEOUT_MS": "1800000",  # a hand-in can take longer than Claude Code's
        "BASH_MAX_TIMEOUT_MS": "1800000",  # usual 10 minutes
    }
    log = folder / f"agent-{number}.jsonl"
    with open(log, "w") as output:
        process = subprocess.Popen(
            [*command, prompt],
            cwd=folder,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=output,
            start_new_session=True,
        )
    (folder / "agent.pid").write_text(str(process.pid))
    begin, decided, seen = time.time(), None, len(tries(folder))
    try:
        while process.poll() is None:
            time.sleep(POLL)
            seen = show_tries(folder, seen)
            if improve.decision(folder):
                decided = decided or time.time()
                if time.time() - decided > GRACE:
                    return None
            elif time.time() - begin > minutes * 60:
                return f"The agent was stopped after {minutes:g} minutes."
            if tokens_left and tokens_in(sessions(folder))["tokens"] >= tokens_left:
                return "The agent was stopped at the token limit."
        show_tries(folder, seen)
        return None
    finally:
        stop_agent(folder)
        process.wait()


def wait_for_person(folder, minutes):
    print(f"Give an agent this file: {folder / 'prompt.md'}", flush=True)
    end, seen = time.time() + minutes * 60, 0
    while not improve.decision(folder) and time.time() < end:
        time.sleep(POLL)
        seen = show_tries(folder, seen)
    if not improve.decision(folder):
        raise SystemExit("No answer yet. Run the same command again to keep waiting.")


def tries(folder):
    path = folder / "tries.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [json.loads(x) for x in lines if x.endswith("}")]


def show_tries(folder, seen):
    found = tries(folder)
    for t in found[seen:]:
        print(
            f"  try {t['number']}   {t['idea']}\n          {t['reason'].splitlines()[0]}",
            flush=True,
        )
    return len(found)


# ---- the target


def profile(chip, passes, output, only=None, shapes=None):
    """Time every step of the practice programs. Runs in its own process, to let go of the GPU."""
    command = [sys.executable, __file__, "profile", str(passes), str(output)]
    command += [only, *(shapes or [])] if only else []
    done = subprocess.run(
        command,
        cwd=HERE,
        env=os.environ | {"DEV": chip},
        capture_output=True,
        text=True,
    )
    if done.returncode:
        raise SystemExit(f"Timing the steps failed on {chip}:\n{done.stderr[-2000:]}")
    return json.loads(output.read_text(encoding="utf-8"))


def write_profile(passes, output, only=None, *shapes):
    import build
    import compiler
    import measure
    import programs

    suite = {only: build.find(only, shapes)} if only else programs.PRACTICE
    loaded, found = compiler.saved(passes), {}
    for name, (fn, sizes) in suite.items():
        plain = sum(s["ms"] for s in measure.steps(fn, sizes, []))
        found[name] = dict(plain=plain, steps=measure.steps(fn, sizes, loaded))
    Path(output).write_text(json.dumps(found), encoding="utf-8")


def choose(found, failed):
    """The program whose slowest step takes the most time, next to all of plain tinygrad's."""

    def order(name):
        slowest = max(s["ms"] for s in found[name]["steps"])
        return failed[name], -slowest / found[name]["plain"]

    return min(found, key=order)


# ---- the rounds


class Run:
    """One run, kept in a folder. It reads everything back from there, so a crash loses nothing."""

    def __init__(self, folder, chip, passes, lessons):
        self.folder, self.chip = folder, chip
        self.passes, self.lessons = passes, lessons
        folder.mkdir(parents=True, exist_ok=True)

    def read(self, name):
        path = self.folder / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def write(self, name, what, folder=None):
        """All or nothing, so a crash can't leave half a file."""
        path = (folder or self.folder) / name
        half = path.with_suffix(".half")
        half.write_text(json.dumps(what, indent=1) + "\n", encoding="utf-8")
        half.replace(path)

    def handoffs(self):
        return sorted(self.folder.glob("handoff-*"))

    def rounds(self):
        files = [f / "round.json" for f in self.handoffs()]
        return [json.loads(f.read_text(encoding="utf-8")) for f in files if f.exists()]

    def newest_passes(self):
        """Where the passes of this run are now: the last accepted hand-in, or the start."""
        kept = [r["kept"] for r in self.rounds() if r["accepted"]]
        return self.folder / (kept[-1] if kept else "start")

    def install(self):
        """Copy the newest passes to where the compiler reads them."""
        (self.folder / "installing").touch()
        new = self.newest_passes()
        for old in self.passes.glob("*.py"):
            if not (new / old.name).exists():
                old.unlink()
        for file in new.glob("*.py"):
            shutil.copy(file, self.passes)
        (self.folder / "installing").unlink()

    def same_passes(self):
        now = self.newest_passes()
        names = [{p.name for p in f.glob("*.py")} for f in (now, self.passes)]
        return names[0] == names[1] and not any(
            filecmp.cmpfiles(now, self.passes, names[0], shallow=False)[1:]
        )

    def begin(self):
        """Start, or carry on after an interruption."""
        first = not (self.folder / "start").exists()
        if first:
            shutil.copytree(self.passes, self.folder / "start-half", dirs_exist_ok=True)
            (self.folder / "start-half").rename(self.folder / "start")
        elif (self.folder / "installing").exists():
            self.install()
        elif not self.same_passes():
            raise SystemExit(
                f"{self.passes} changed since {self.folder.name} last ran, and going on would undo "
                "that. Start a new run with --run <name>."
            )
        with open(self.folder / "human.jsonl", "a", encoding="utf-8") as file:
            what = "started the run" if first else "started it again"
            file.write(json.dumps(dict(time=now(), what=what)) + "\n")
        for folder in self.handoffs():
            if not (folder / "prompt.md").exists():
                shutil.rmtree(folder)  # it was interrupted while the folder was being made
            elif not (folder / "round.json").exists():
                stop_agent(folder)

    def state(self):
        """What is broken at the start, and how fast it is. Worked out once per run."""
        if (found := self.read("start.json")) is None:
            chips = [c for c in improve.CHIPS if improve.can_open(c)]
            if self.chip not in chips:
                raise SystemExit(f"tinygrad can't open {self.chip} here. See docs/SETUP.md.")
            print("Checking and timing the passes we start with.", flush=True)
            passes, broken = self.folder / "start", {}
            with improve.gpu(self.folder):
                for chip in chips:
                    _, problems = improve.check_on(chip, passes, 0)
                    if problems:
                        broken[chip] = problems
                times, problem = improve.time_on(self.chip, passes, passes)
            if times is None:
                raise SystemExit(f"Timing failed on {self.chip}:\n{problem}")
            speed = improve.average({p: t["plain"] / t["after"] for p, t in times.items()})
            found = dict(chips=chips, broken=broken, over_plain=round(speed, 4))
            self.write("start.json", found)
        return found

    def next_round(self, setup, only, shapes):
        """Pick a target and make the agent's folder."""
        start, rounds = self.state(), self.rounds()
        # Whatever is accepted passes every check, so only the start can be broken.
        broken = {} if any(r["accepted"] for r in rounds) else start["broken"]
        if broken:
            name, text = "broken checks", improve.report_broken(broken)
            why = f"{sum(map(len, broken.values()))} checks fail"
        else:
            with improve.gpu(self.folder):
                output = self.folder / "profile.json"
                found = profile(self.chip, self.passes, output, only, shapes)
            failed = collections.Counter(r["target"] for r in rounds if not r["accepted"])
            name = choose(found, failed)
            plain, steps = found[name]["plain"], found[name]["steps"]
            slowest = max(steps, key=lambda s: s["ms"])
            why = (
                f"{slowest['name']} takes {slowest['ms']:.2f} ms, all of plain tinygrad {plain:.2f}"
            )
            used = [p.stem for p in self.passes.glob("*.py") if f'"{self.chip}"' in p.read_text()]
            text = improve.report(name, steps, sorted(used), plain)
        return improve.hand_off(
            self.folder,
            self.chip,
            name,
            text,
            setup,
            self.passes,
            self.lessons,
            dict(chips=start["chips"], broken=sorted(broken), why=why, began=now()),
        )

    def close(self, folder, ended):
        """Write down how a round went. From here on it counts."""
        if improve.decision(folder) is None:
            last = tries(folder)[-1] if tries(folder) else dict(kind="no answer")
            about = {k: last[k] for k in ("idea", "kind") if k in last}
            improve.finish(folder, dict(accepted=False, reason=ended) | about)
        result, job = (
            improve.decision(folder),
            json.loads((folder / "job.json").read_text()),
        )
        used = tokens_in(sessions(folder))
        if not sessions(folder) and "tokens" in result:  # noted by hand, see improve.py used
            used |= dict(tokens=result["tokens"], known=True, exact=True)
        keys = (
            "number",
            "idea",
            "accepted",
            "kind",
            "reason",
            "speedup",
            "over_plain",
            "time",
        )
        lesson = folder / "lesson.md"
        self.write(
            "round.json",
            dict(
                round=int(folder.name.split("-")[1]),
                target=job["program"],
                why=job["why"],
                accepted=result["accepted"],
                kind=result.get("kind", ""),
                reason=result["reason"],
                idea=result.get("idea", ""),
                kept=f"{folder.name}/try-{result['number']}" if result["accepted"] else None,
                over_plain=result.get("over_plain", {}).get(self.chip),
                tries=[{k: t[k] for k in keys if k in t} for t in tries(folder)],
                sessions=len(sessions(folder)),
                used=used,
                began=job["began"],
                ended=now(),
                lesson=lesson.read_text(encoding="utf-8").strip() if lesson.exists() else "",
            ),
            folder,
        )
        if result["accepted"]:
            self.install()
        self.save_lessons()

    def save_lessons(self):
        """The last rounds' own words, below what was there before. The next agent reads them."""
        head = "\n**From the last automatic run**\n"
        text = self.lessons.read_text(encoding="utf-8").split(head)[0].rstrip() + "\n" + head
        for r in self.rounds()[-6:]:
            result = "accepted" if r["accepted"] else r["kind"] or "sent back"
            text += f"- Round {r['round']}, {r['target']}: {r['idea'] or 'no idea'} ({result}).\n"
            bullets = [x.strip(" -*") for x in r["lesson"].splitlines() if x.strip(" -*#")]
            text += "".join(f"  - {x[:300]}\n" for x in bullets[:4])
        self.lessons.write_text(text, encoding="utf-8", newline="\n")

    def used(self):
        return sum(r["used"]["tokens"] for r in self.rounds())

    def should_stop(self, rounds, max_tokens, can_count):
        done = self.rounds()
        streak = [r["accepted"] for r in done[-PATIENCE:]]
        if len(streak) == PATIENCE and not any(streak):
            return f"{PATIENCE} rounds in a row brought nothing"
        if len(done) >= rounds:
            return f"{len(done)} rounds done"
        if max_tokens and self.used() >= max_tokens:
            return "the token limit is reached"
        if max_tokens and can_count and not all(r["used"]["known"] for r in done):
            return "the agent doesn't say how many tokens it used (--max-tokens 0 goes on anyway)"
        return None

    def results(self, agent, limits, stopped):
        """Everything the chart and the README need, written after every round."""
        rounds, start = self.rounds(), self.read("start.json") or {}
        speed = start.get("over_plain")
        for r in rounds:
            speed = r["over_plain"] or speed if r["accepted"] else speed
            r["speed_after"] = speed
        tried = [t for r in rounds for t in r["tries"]]
        human = (self.folder / "human.jsonl").read_text(encoding="utf-8").splitlines()
        used = [r["used"] for r in rounds]
        total = dict(
            rounds=len(rounds),
            rounds_accepted=sum(r["accepted"] for r in rounds),
            tries=len(tried),
            tries_accepted=sum(t["accepted"] for t in tried),
            sent_back=dict(collections.Counter(t["kind"] for t in tried if not t["accepted"])),
            tokens=sum(u["tokens"] for u in used),
            cache_reads=sum(u["cache_reads"] for u in used),
            dollars_estimate=round(sum(u["dollars_estimate"] for u in used), 2),
            tokens_exact=all(u["exact"] for u in used),
        )
        about = dict(chip=self.chip, agent=agent, limits=limits, stopped=stopped, finished=now())
        found = about | dict(
            total=total,
            what_tokens_include=COUNTED,
            human_steps=[json.loads(x) for x in human],
            broken_at_start={c: len(p) for c, p in start.get("broken", {}).items()},
            speed_at_start=start.get("over_plain"),
            rounds=rounds,
        )
        self.write("results.json", found)
        import charts

        charts.loop(found, self.folder / "chart.svg")
        return found


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S %z")


def interrupted(*_):
    raise KeyboardInterrupt


def improve_passes(run, agent, rounds, max_tokens, minutes, setup, only, shapes, hidden=()):
    """All rounds. Returns the results."""
    command, stopped = command_for(agent, hidden), None
    signal.signal(signal.SIGTERM, interrupted)
    limits = dict(rounds=rounds, max_tokens=max_tokens, minutes=minutes, patience=PATIENCE)
    with open(run.folder / "running.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{run.folder.name} is already running.") from None
        try:
            run.begin()
            while True:
                waiting = [f for f in run.handoffs() if not (f / "round.json").exists()]
                stopped = None if waiting else run.should_stop(rounds, max_tokens, command)
                if stopped:
                    break
                one_round(run, waiting, command, max_tokens, minutes, setup, only, shapes)
                run.results(agent, limits, None)
        except KeyboardInterrupt:
            raise SystemExit("\nInterrupted. Run the same command again to carry on.") from None
        found = run.results(agent, limits, stopped)
    t = found["total"]
    print(f"\nStopped: {stopped}.")
    print(f"{t['tries_accepted']} of {t['tries']} hand-ins accepted, {t['tokens']:,} tokens used.")
    first = found["speed_at_start"]
    last = found["rounds"][-1]["speed_after"] if found["rounds"] else first
    print(f"Average speedup over plain tinygrad: {first}x at the start, {last}x now.")
    print(f"Results and chart: {run.folder}")
    return found


def one_round(run, waiting, command, max_tokens, minutes, setup, only, shapes):
    folder = waiting[0] if waiting else run.next_round(setup, only, shapes)
    job = json.loads((folder / "job.json").read_text())
    again = ", carrying on" if waiting else ""
    print(
        f"\nRound {int(folder.name.split('-')[1])}{again}: {job['program']} ({job['why']})",
        flush=True,
    )
    ended = None
    if improve.decision(folder) is None:
        if command is None:
            wait_for_person(folder, minutes)
        elif len(sessions(folder)) >= SESSIONS:
            ended = f"The agent was interrupted {SESSIONS} times."
        else:
            left = max_tokens and max(1, max_tokens - run.used())
            ended = run_agent(folder, command, minutes, left)
    run.close(folder, ended or "The agent stopped without an accepted change.")
    done = json.loads((folder / "round.json").read_text(encoding="utf-8"))
    about = (
        "" if done["used"]["exact"] else " (at least)" if done["used"]["known"] else " (unknown)"
    )
    result = "kept" if done["accepted"] else f"not kept: {done['reason'].splitlines()[0]}"
    print(f"  {result}\n  {done['used']['tokens']:,} tokens{about}", flush=True)


if __name__ == "__main__":
    assert sys.argv[1] == "profile", "start the loop with build.py --improve"
    write_profile(*sys.argv[2:])
