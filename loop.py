"""The loop: improve the passes in rounds, without anyone watching. build.py --improve runs it.

A round picks a target, starts an agent on it, and keeps its passes if the compiler accepts them.
Broken checks come first. After that it's the step that still costs the most, next to what plain
code needs for the whole program. A target that didn't work out goes to the back.

It stops after --rounds, at --max-tokens, or after 2 rounds in a row without a gain. Everything is
in work/<run>/. If it's interrupted, run the same command again and it carries on.
"""

import collections
import contextlib
import fcntl
import filecmp
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import compilers
import ideas
import improve
from parts import Checked

HERE = Path(__file__).resolve().parent
PATIENCE = 2  # rounds in a row without a gain
BY_HAND = ("wait", "harness")  # the loop doesn't start these itself
SESSIONS = 3  # how often an interrupted agent is started again on the same round
GRACE = 600  # seconds an agent gets after the decision, to write down its lesson
POLL = 2
REPORTED = (
    "Counted from each subagent's own log: input, cache writes and output. When an agent waits for "
    "long, its whole conversation is written to the cache again, and that counts too. Without a "
    "log, it's what the user's coding agent reported. That is also in `reported`. "
    "Tokens spent outside the loop, for example on building it, are not included."
)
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
    if agent in BY_HAND:
        return None
    if agent != "claude":
        return shlex.split(agent)
    # // starts an absolute path in Claude Code's rules.
    hide = [f"Read(/{Path(p).resolve()})" for p in (*HERE.rglob("held_out.py"), *hidden)]
    tools = ["Read", "Glob", "Grep", "Edit(./**)", "Write(./**)"]
    tools.append(f"Bash(python {HERE}/improve.py *)")
    command = ["claude", "-p", "--output-format", "stream-json", "--verbose"]
    command += ["--max-budget-usd", "5", "--strict-mcp-config"]
    if model := os.environ.get("AGENT_MODEL"):  # the full name, since a short one can move on
        command += ["--model", model]
    return [*command, "--allowedTools", *tools, "--disallowedTools", *hide, "--"]


def refuse_surprise_bills(agent, allowed):
    """Stop before an agent can bill an API account, unless the user said that's fine."""
    if allowed or agent in BY_HAND:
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


def made_with(logs):
    """The full names of the models that wrote these logs, and the versions of the coding agent."""
    models, versions = set(), set()
    for log in logs:
        for text in log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                line = json.loads(text)
                if line["type"] == "assistant" and "model" in line["message"]:
                    models.add(line["message"]["model"])
                versions.add(line.get("version") or line.get("claude_code_version"))
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
    return dict(models=sorted(models - {"<synthetic>"}), versions=sorted(versions - {None}))


def stop_because(log, most, model=None):
    """Why an agent has to stop now, or None: too many new tokens, or not the model we asked for."""
    if (new := tokens_in([log])["tokens"]) >= most:
        return f"{new:,} new tokens, and the limit is {most:,}."
    if model and (others := set(made_with([log])["models"]) - {model}):
        return f"it runs on {', '.join(others)}, not {model}."
    return None


def tokens_in(logs):
    """What the agents' own output says they used. known: is there a count at all? exact: did every
    session finish and give its totals? Until then the output tokens are only a lower bound.

    Reads what Claude Code prints. Any other agent can print lines of its own, one per step:
    {"type": "tokens", "new": 1234, "cache_reads": 5000}"""
    total = dict(
        tokens=0,
        cache_reads=0,
        dollars_estimate=0.0,
        known=bool(logs),
        exact=bool(logs),
    )
    for log in logs:
        messages, final, own = {}, None, []
        for text in log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                line = json.loads(text)
                if line["type"] == "assistant":
                    messages[line["message"]["id"]] = line["message"]["usage"]
                elif line["type"] == "result":
                    final = line
                elif line["type"] == "tokens":
                    new, again = int(line["new"]), int(line.get("cache_reads", 0))
                    own.append(dict(input_tokens=new, cache_read_input_tokens=again))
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
        used += own
        total["known"] &= bool(used)
        total["exact"] &= bool(own or (used and final))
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


def profile(chip, passes, output, only=None, shapes=None, family=None):
    """Time every step of the practice programs. Runs in its own process, to let go of the GPU."""
    if chip == "NPU":
        done = improve.on_npu(
            [*([only] if only else []), "--passes", passes, "--profile", output]
            + (["--family", family] if family else [])
        )
        if done.returncode:
            raise SystemExit(f"Timing the steps failed on the NPU:\n{done.stderr[-2000:]}")
        return json.loads(output.read_text(encoding="utf-8"))
    command = [sys.executable, __file__, "profile", str(passes), str(output)]
    command += [only or f"family:{family}", *(shapes or [])] if only or family else []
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

    if (only or "").startswith("family:"):
        suite = programs.FAMILIES[only.removeprefix("family:")]
    else:
        suite = {only: build.find(only, shapes)} if only else programs.PRACTICE
    loaded, found = compiler.saved(passes), {}
    for name, (fn, sizes) in suite.items():
        plain = sum(s["ms"] for s in measure.steps(fn, sizes, []))
        found[name] = dict(plain=plain, steps=measure.steps(fn, sizes, loaded))
    Path(output).write_text(json.dumps(found), encoding="utf-8")


def write_model_profile(passes, output, name, chunk):
    import compiler
    import models

    loaded = compiler.saved(passes)
    found = [models.steps(name, n, loaded) for n in (int(chunk), 1)]
    Path(output).write_text(json.dumps(found), encoding="utf-8")


def profile_model(chip, passes, output, name, chunk):
    command = [
        sys.executable,
        __file__,
        "profile-model",
        str(passes),
        str(output),
        name,
        str(chunk),
    ]
    env = os.environ | {"DEV": chip, "TUPLE_ORDER": "0"}
    done = subprocess.run(command, cwd=HERE, env=env, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"Timing the model's steps failed on {chip}:\n{done.stderr[-2000:]}")
    return json.loads(output.read_text(encoding="utf-8"))


def checks_now():
    """Changes when somebody changes the checks."""
    names = [compilers.now().folder / f"{x}.py" for x in ("checks", "programs", "models", "npu")]
    files = [f for f in [*names, HERE / "judging.py", HERE / "parts.py"] if f.exists()]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def wrong_in(found):
    """{chip: what is wrong}, for what improve.check_all returned. It stops if a check couldn't run,
    because then nobody knows where the passes stand."""
    found = {chip: Checked(*x) for chip, x in found.items()}
    for chip, x in found.items():
        if x.waiting:
            names = ", ".join(x.waiting[:5])
            raise SystemExit(f"{len(x.waiting)} checks couldn't run on {chip}, such as {names}")
    return {chip: x.wrong for chip, x in found.items() if x.wrong}


def in_vain(a_round):
    """Whether a round made nothing faster. It may have been kept for making passes shorter."""
    return not a_round["accepted"] or (a_round.get("gain") or 0) < improve.FASTER


def choose(found, failed):
    """The program whose slowest step takes the most time, next to the whole plain version."""

    def order(name):
        slowest = max(s["ms"] for s in found[name]["steps"])
        return failed[name], -slowest / found[name]["plain"]

    return min(found, key=order)


# ---- the rounds


LESSONS = "\n**From the last automatic run**\n"


class Run:
    """One run, kept in a folder. It reads everything back from there, so a crash loses nothing."""

    def __init__(self, folder, chip, passes, lessons, model=None, family=None):
        self.model, self.family = model, family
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

    def begin(self, harness=False):
        """Start, or carry on after an interruption."""
        first = not (self.folder / "start").exists()
        if first:
            shutil.copytree(self.passes, self.folder / "start-half", dirs_exist_ok=True)
            (self.folder / "start-half").rename(self.folder / "start")
            known = self.lessons.read_text(encoding="utf-8")  # this run's lessons go below these
            known = known.replace(LESSONS, "\n**From an earlier run**\n")
            self.lessons.write_text(known, encoding="utf-8", newline="\n")
        elif (self.folder / "installing").exists():
            self.install()
        elif not self.same_passes():
            raise SystemExit(
                f"{self.passes} changed since {self.folder.name} last ran, and going on would undo "
                "that. Start a new run with --run <name>."
            )
        if first or not harness:  # a harness calls again after every round, and that's no person
            improve.human(self.folder, "started the run" if first else "started it again")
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
                raise SystemExit(
                    f"{compilers.now().name} can't open {self.chip} here. See docs/SETUP.md."
                )
            print("Checking and timing the passes we start with.", flush=True)
            passes, broken = self.folder / "start", {}
            with improve.gpu():
                for chip, problems in wrong_in(improve.check_all(chips, passes, 0)).items():
                    broken[chip] = problems
                times, problem = improve.time_on(self.chip, passes, passes, self.family)
            if times is None:
                raise SystemExit(f"Timing failed on {self.chip}:\n{problem}")
            speed = improve.average(
                {p: t["plain"] / t["after"] for p, t in improve.counted(times).items()}
            )
            found = dict(chips=chips, broken=broken, over_plain=round(speed, 4))
            if self.model:
                found |= self.time_model(passes)
            self.write("start.json", found)
        return found

    def broken_now(self, start):
        """Which checks the newest passes fail. Whatever is accepted passes every check, so that can
        only be so at the start, or when somebody added a check since."""
        kept, checks = sum(r["accepted"] for r in self.rounds()), checks_now()
        last = self.read("checked.json") or dict(kept=0, checks=checks, broken=start["broken"])
        if last["checks"] != checks:
            print("The checks changed, so the newest passes are checked again.", flush=True)
            with improve.gpu():
                found = improve.check_all(start["chips"], self.newest_passes(), 0)
            last = dict(broken=wrong_in(found))
        elif last["kept"] != kept:
            last = dict(broken={})
        self.write("checked.json", last | dict(kept=kept, checks=checks))
        return last["broken"]

    def time_model(self, passes):
        """How fast the model is in plain tinygrad and with the passes we start with."""
        import models

        with improve.gpu():
            default = models.try_size(self.chip, self.model, 1, None)  # what tinygrad does itself
            both = {"plain": None, "ours": passes}
            times, problem, sizes, _ = models.compare(self.chip, self.model, both)
        if times is None or isinstance(default, str):
            raise SystemExit(f"Timing {self.model} failed: {problem or default}")
        speed = models.per_second(times)
        return dict(
            model=self.model,
            model_plain={w: t["plain"] for w, t in times.items()},
            plain_speed={w: t["plain"] for w, t in speed.items()},
            default_speed={
                "read": round(models.PROMPT * 1000 / default["read"], 1),
                "short": round(models.SHORT * 1000 / default["short"], 1),
                "write": round(models.ANSWER * 1000 / default["write"], 1),
            },
            speed={w: t["ours"] for w, t in speed.items()},
            sizes=sizes["ours"],
            plain_sizes=sizes["plain"],
        )

    def model_now(self):
        """(tokens per second, results per chunk size) with the newest passes."""
        start = self.state()
        speed, sizes = dict(start["speed"]), start["sizes"]
        for r in self.rounds():
            if r["accepted"] and r["model_result"]:
                sizes = r["model_result"]["sizes"]
                for what, ms in r["model_result"]["ms"].items():  # the gain, measured side by side
                    speed[what] = round(speed[what] * ms["before"] / ms["after"], 1)
        return speed, sizes

    def model_report(self, start):
        import models

        speed, sizes = self.model_now()
        chunk = models.best(sizes)["chunk"]
        with improve.gpu():
            output = self.folder / "profile.json"
            about = (self.chip, self.passes, output, self.model, chunk)
            reading, writing = improve.undisturbed(lambda: profile_model(*about))
        shown = models.show_sizes(sizes)
        plain, used = start["plain_speed"], self.pass_names()
        about = (plain, speed, shown, reading, writing, chunk)
        return improve.report_model(self.model, self.chip, used, *about)

    def pass_names(self):
        return sorted(p.stem for p in self.passes.glob("*.py") if f'"{self.chip}"' in p.read_text())

    def almost(self):
        """The best change to the newest passes that was sent back with right answers, if any."""
        found = [x for x in self.earlier() if x[1]["kind"] in ("slower", "too little gain")]
        return max(found, key=lambda x: improve.best_gain(x[1]), default=None)

    def earlier(self):
        """Every change to the newest passes that was sent back, the oldest first, so a number in a
        lesson keeps its meaning: [(folder, record)]."""
        found = []
        for folder in reversed(self.handoffs()):
            if not (folder / "round.json").exists():
                continue
            if json.loads((folder / "round.json").read_text(encoding="utf-8"))["accepted"]:
                break
            found = [(folder / f"try-{t['number']}", t) for t in tries(folder)] + found
        return found

    def next_round(self, setup, only, shapes):
        """Pick a target and make the agent's folder."""
        start, rounds = self.state(), self.rounds()
        broken = self.broken_now(start)
        if broken:
            name, text = "broken checks", improve.report_broken(broken)
            why = f"{sum(map(len, broken.values()))} checks fail"
        elif self.model:
            name, text = self.model, self.model_report(start)
            speed = self.model_now()[0]
            why = f"reads {speed['read']} and writes {speed['write']} tokens per second"
        else:
            with improve.gpu():
                output = self.folder / "profile.json"
                about = (self.chip, self.passes, output, only, shapes, self.family)
                found = improve.undisturbed(lambda: profile(*about), self.chip)
            name = choose(found, collections.Counter(r["target"] for r in rounds if in_vain(r)))
            plain, steps = found[name]["plain"], found[name]["steps"]
            slowest = max(steps, key=lambda s: s["ms"])
            why = (
                f"{slowest['name']} takes {slowest['ms']:.2f} ms, "
                f"all of {compilers.now().plain} {plain:.2f}"
            )
            text = improve.report(name, steps, self.pass_names(), plain)
        return improve.hand_off(
            self.folder,
            self.chip,
            name,
            text,
            setup,
            self.passes,
            self.lessons,
            dict(chips=start["chips"], broken=sorted(broken), why=why, began=now())
            | dict(model=self.model, model_plain=start.get("model_plain"), family=self.family)
            | dict(model_sizes=self.model_now()[1] if self.model else None),
            None if broken else self.almost(),
            self.earlier() if broken else (),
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
        used = tokens_in(sessions(folder)) | dict(made_with=made_with(sessions(folder)))
        if note := noted(folder):  # what the harness said, see improve.py used
            known = note["tokens"] >= 0
            used |= dict(tokens=max(0, note["tokens"]), known=known, exact=known)
            if (log := note.get("transcript", {})).get("known"):
                used |= {k: log[k] for k in ("tokens", "cache_reads", "known")}
                used["reported"] = note["tokens"]
            used |= {k: note[k] for k in ("transcript", "looked", "made_with") if k in note}
        keys = (
            "number",
            "idea",
            "accepted",
            "kind",
            "reason",
            "speedup",
            "over_plain",
            "tokens_per_second",
            "checks",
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
                gain=result.get("speedup", {}).get(self.chip),
                model_result=result.get("model_result"),
                guard_result=result.get("guard_result"),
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
        text = self.lessons.read_text(encoding="utf-8").split(LESSONS)[0].rstrip() + "\n" + LESSONS
        for r in self.rounds()[-10:]:
            # Every hand-in, because an agent may give up after a try that was timed.
            handed_in = [
                f"{t.get('idea') or 'no idea given'} ({t['kind']}, {ideas.measured(t)})"
                for t in r["tries"]
            ]
            result = "accepted" if r["accepted"] else "not accepted"
            text += f"- Round {r['round']}, {r['target']}, {result}. The loop judged: "
            text += "; ".join(handed_in or ["nothing, no change was handed in"]) + ".\n"
            bullets = [x.strip().removeprefix("- ").strip() for x in r["lesson"].splitlines()]
            text += "".join(f"  - {shorten(x)}\n" for x in [x for x in bullets if x][:4])
        self.lessons.write_text(text, encoding="utf-8", newline="\n")

    def used(self):
        return sum(r["used"]["tokens"] for r in self.rounds())

    def should_stop(self, rounds, max_tokens, can_count):
        done = self.rounds()
        notes = (self.folder / "human.jsonl").read_text(encoding="utf-8").splitlines()
        skipped = [json.loads(x).get("skip") for x in notes]  # say if the loop itself was at fault
        counted = [r["accepted"] for i, r in enumerate(done, 1) if i not in skipped]
        streak = counted[-PATIENCE:]
        if len(streak) == PATIENCE and not any(streak):
            return f"{PATIENCE} rounds in a row brought nothing"
        if len(done) >= rounds:
            return f"{len(done)} rounds done"
        if max_tokens and self.used() >= max_tokens:
            return "the token limit is reached"
        most = max((r["used"]["tokens"] for r in done), default=0)
        if max_tokens and not can_count and self.used() + most > max_tokens:
            return "another round like the biggest one would pass the token limit"
        if max_tokens and can_count and not all(r["used"]["known"] for r in done):
            return "the agent doesn't say how many tokens it used (--max-tokens 0 goes on anyway)"
        return None

    def results(self, agent, limits, stopped):
        """Everything the chart and the README need, written after every round."""
        rounds, start = self.rounds(), self.read("start.json") or {}
        speed = start.get("over_plain")
        for r in rounds:
            if r["accepted"] and speed:  # gains are measured side by side, so they multiply
                speed *= r["gain"] or 1
            r["speed_after"] = speed and round(speed, 3)
        if self.model and start:
            read = start["speed"]
            for r in rounds:
                if r["accepted"] and r["model_result"]:
                    ms = r["model_result"]["ms"]
                    read = {
                        w: round(x * ms[w]["before"] / ms[w]["after"], 1) for w, x in read.items()
                    }
                r["model_after"] = read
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
            tokens_exact=None if agent in BY_HAND else all(u["exact"] for u in used),
        )
        about = dict(
            chip=self.chip,
            family=self.family,
            agent=agent,
            limits=limits,
            stopped=stopped,
            finished=now(),
        )
        found = about | dict(
            total=total,
            what_tokens_include=REPORTED if agent in BY_HAND else COUNTED,
            human_steps=[json.loads(x) for x in human],
            broken_at_start={c: len(p) for c, p in start.get("broken", {}).items()},
            speed_at_start=start.get("over_plain"),
            model={k: start.get(k) for k in ("model", "default_speed", "plain_speed", "speed")},
            rounds=rounds,
        )
        self.write("results.json", found)
        import charts

        charts.loop(found, self.folder / "chart.svg")
        return found


def shorten(text, most=700):
    """Whole sentences only, or the next agent loses the point. The last one is often the best."""
    if len(text) <= most:
        return text
    start, last = text[: most // 2], text[-most // 2 :]
    return f"{start[: start.rfind('. ') + 1]} [...] {last[last.find('. ') + 2 :]}"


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
            run.begin(agent == "harness")
            while True:
                waiting = [f for f in run.handoffs() if not (f / "round.json").exists()]
                stopped = None if waiting else run.should_stop(rounds, max_tokens, command)
                if stopped:
                    break
                if agent == "harness" and not ready(waiting):
                    return hand_over(run, waiting, setup, only, shapes, max_tokens)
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
    print(f"Average speedup over {compilers.now().plain}: {first}x at the start, {last}x now.")
    if run.model:
        speed = found["rounds"][-1]["model_after"] if found["rounds"] else found["model"]["speed"]
        print(
            f"{run.model}, tokens per second: {found['model']['speed']} at the start, {speed} now."
        )
    print(f"Results and chart: {run.folder}")
    return found


def noted(folder):
    path = folder / "used.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def ready(waiting):
    """Did the harness's agent finish, and do we know what it used?"""
    return bool(waiting and noted(waiting[0]))


def hand_over(run, waiting, setup, only, shapes, max_tokens):
    """Say what the harness should do next. It comes back with the same command afterwards."""
    folder = waiting[0] if waiting else run.next_round(setup, only, shapes)
    job = json.loads((folder / "job.json").read_text())
    print(f"\nRound {int(folder.name.split('-')[1])}: {job['program']} ({job['why']})")
    print("\n1. Start one new subagent with exactly this prompt, and nothing else:\n")
    print(f"   Read {improve.shown(folder / 'prompt.md')} and do what it says.")
    print(
        "\n2. When it has finished, note the tokens your harness reports for it (-1 if unknown):\n"
    )
    print(f"   python improve.py used {folder} <tokens> --transcript <its log, if there is one>")
    print("\n3. Run this same command again.")
    print("\nIf your harness can stop a subagent, run this next to it. It ends at the limit:\n")
    print(f"   python improve.py watch {folder} <its log> --most {max_tokens}")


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


SHARED = "ask build charts compilers ideas improve judging loop parts picture".split()
ITS = "breaker checks compiler look measure models npu npu_lm npu_runner programs".split()


def workspace(folder):
    """A copy with only what a run needs, so agents don't come across the held-out programs, their
    results, or the kernels that tinygrad already has for other chips. Only for the compiler that
    COMPILER names."""
    folder, compiler = Path(folder), compilers.now()
    its = folder / compiler.folder.relative_to(HERE)
    its.mkdir(parents=True)
    for name in SHARED:
        shutil.copy(HERE / f"{name}.py", folder)
    for name in [f"{x}.py" for x in ITS] + ["prompt.md", "lessons.md"]:
        if (compiler.folder / name).exists():
            shutil.copy(compiler.folder / name, its)
    shutil.copytree(
        compiler.folder / "passes", its / "passes", ignore=shutil.ignore_patterns("__*")
    )
    skip = shutil.ignore_patterns("__pycache__", *compiler.skip)
    shutil.copytree(compiler.source(), folder / f"{compiler.package}-source", ignore=skip)
    print(f"Run the loop from {folder}. Accepted passes end up in its passes/.")


if __name__ == "__main__":
    compilers.use()
    if sys.argv[1:2] == ["profile"]:
        write_profile(*sys.argv[2:])
    elif sys.argv[1:2] == ["profile-model"]:
        write_model_profile(*sys.argv[2:])
    elif sys.argv[1:2] == ["workspace"]:
        workspace(sys.argv[2])
    else:
        raise SystemExit("Start the loop with build.py --improve")
