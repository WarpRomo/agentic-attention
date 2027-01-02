"""The handoffs between the compiler and an agent.

compiler -> agent    report.md: where the time goes, the slowest step, which passes acted on it
agent -> compiler    an edited copy of passes/, or "nothing worth doing"
compiler             checks the answers, times it, and accepts it or sends it back with the reason

loop.py runs this. An agent hands in its work with:

    python improve.py hand-in <its folder>
    python improve.py nothing <its folder> "why"
"""

import argparse
import contextlib
import fcntl
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from concurrent import futures
from pathlib import Path

import ask
import compilers
from parts import Checked

HERE = Path(__file__).resolve().parent
CHIPS = {
    "CL": "an Intel laptop GPU (Core Ultra 7 255HX, 16 lanes, no matrix units), through OpenCL",
    "CUDA": "an NVIDIA RTX 5060 laptop GPU (Blackwell, 32 lanes, 8 GB), through CUDA",
    "CPU": "the processor of a laptop, an Intel Core Ultra 7 255HX with 20 cores",
    "NPU": "an Intel NPU (in a Core Ultra 7 255HX), through OpenVINO. It has no kernels: `npu.py` \
translates tinygrad's graph into OpenVINO operations, and Intel's compiler does the rest. So only \
the `graph` function of a pass is used, and `npu.py`, not `measure.py`, checks and times programs. \
A pass can also ask for any of OpenVINO's own operations (see `native` in `npu.py`)",
}
FASTER = 1.03  # accept a change that makes the practice programs this much faster on average,
FEWER = 10  # or saves this many lines without making them slower,
SLOWEST = 0.97  # as long as no single program gets slower than this.
RANDOM = 40  # random programs to check, new ones for every hand-in
NOISE = 0.02  # a result this close to a limit, on either side, is timed in more fresh starts
MORE = 4  # this many more. All of them count.
LOOKS = 15  # how often an agent can look at a program between hand-ins, see look()
LOOK_LENGTH = 12000  # characters it gets to see
EARLIER = """- `earlier/`: every repair that was sent back so far, each with a `sent-back.md` that \
says why. One may have fixed what another broke. Use what you like from them, or nothing.
"""
ALMOST = """- `almost/`: these passes with the best change that was sent back, and `almost.md` \
says why. Use what you like from it, or nothing.
"""
LEFT = """- `not-accepted/`: unfinished work that the last agent left for you. It never passed the \
checks. Its lesson says more. Use what you like from it, or nothing.
"""
LOOK = """ You can also look first, up to {looks} times: `{command} look {inside} "cached 8 \
heads"`. It takes words from the name of a check or a practice program (or `random program 123`), \
checks that with your passes, and shows its kernels and their code, or where it crashed. What your \
passes print shows up too. `--chip` picks another chip. When something is wrong and you don't know \
why, look before you guess."""
SETUPS = {  # how many times an agent can hand in, whether it hears back, whether it gets lessons
    "one-shot": (1, False, False),
    "handoffs": (3, True, False),
    "memory": (3, True, True),
}


WAITS = """{count} checks couldn't run here, not even alone and without your passes, so nobody can \
say that your change is right. That isn't your fault, and mostly the chip's memory is full:
{names}
Wait ten minutes, then hand in the same again. If this stays so, stop and say it."""
OR_MODEL = """ It is also accepted if `{name}` gets at least 1.03x faster at reading a long prompt \
({long} tokens), at reading a short one ({short} tokens, so in smaller chunks) or at writing, and \
none of the three gets slower than 0.97x. That model is what we want faster now. `{guard}` in \
`models.py` has other sizes and is timed the same way. It must not get slower than 0.97x either."""


def lines(folder):
    return sum(len(p.read_text(encoding="utf-8").splitlines()) for p in Path(folder).glob("*.py"))


def host(chip):
    """The device that tinygrad itself uses. For the NPU, that's any other one: it makes the graph
    and the exact answers."""
    return chip if chip != "NPU" else next((c for c in ("CL", "CUDA") if can_open(c)), "CPU")


def can_open(chip):
    if chip == "NPU":
        return bool(os.environ.get("NPU_PYTHON"))  # it's optional, so only if it was set up
    compiler = compilers.now()
    if chip not in compiler.chips:
        return False
    command = [sys.executable, "-c", compiler.opens, chip]
    return subprocess.run(command, capture_output=True).returncode == 0


holding = None  # the open lock files, while we have them


@contextlib.contextmanager
def gpu(short=False):
    """One at a time on this computer, also across projects, or they'd slow each other down.

    Long jobs first wait in a line of their own, and only the first in line waits for the lock. So
    a short job, of up to a minute, waits for at most two of them.
    """
    path = Path(os.environ.get("GPU_LOCK") or Path.home() / ".cache" / "gpu.lock")
    global holding
    path.parent.mkdir(exist_ok=True)
    with open(f"{path}.line", "w") as line, open(path, "w") as lock:
        files = [lock] if short else [line, lock]  # always in this order, or two could wait forever
        take(files)
        holding = files
        try:
            yield
        finally:
            holding = None
    time.sleep(PAUSE)


def take(files):
    """Wait for the locks, and say so every few minutes. Silence looks like a stuck job."""
    began, done = time.time(), threading.Event()

    def tell():
        wait = TELL[0]
        while not done.wait(wait):
            minutes = (time.time() - began) / 60
            text = f"Another job has the GPU. This one waits for it, {minutes:.0f} min by now. "
            text += "Nothing is wrong with yours. It goes on by itself, so just wait."
            print(text, file=sys.stderr, flush=True)
            wait = TELL[1]

    teller = threading.Thread(target=tell, daemon=True)
    teller.start()
    try:
        for file in files:
            fcntl.flock(file, fcntl.LOCK_EX)
    finally:
        done.set()
        teller.join()


TELL = 20, 300  # seconds until we first say that we're waiting, and between the next times


def let_go(files):
    for file in reversed(files):
        fcntl.flock(file, fcntl.LOCK_UN)


PAUSE = 1  # seconds. Who takes the lock again at once gets it before those who wait have woken up


def give_way():
    """Let whoever waits for the lock have a turn. Judging takes many minutes, in several steps."""
    if holding:
        let_go(holding)
        time.sleep(PAUSE)
        take(holding)


def in_turns(jobs, most=480):
    """Go through jobs with the lock, and let others have a turn after so many seconds."""
    with gpu():
        began = time.time()
        for job in jobs:
            if time.time() - began > most:
                give_way()
                began = time.time()
            yield job


MOST = 25  # percent of the GPU that may be in use before we time. An idle desktop shows about 10


def busy():
    """How much of an NVIDIA GPU is in use right now, in percent. None if we can't tell."""
    command = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=20)
        return int(done.stdout.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


last_quiet = 0.0  # when we last saw a quiet GPU


def wait_for_quiet(looks=15, pause=2, fades=5, away=60):
    """A game or another program on the same GPU makes every time wrong, so wait until it stops.

    The GPU has to stay quiet for a while, because a game has short breaks. Work that just ended
    still shows for a few looks. If it goes on longer, something doesn't use the lock. That can take
    hours, so others get the lock for a minute at a time, for work that a game doesn't disturb. We
    only judge while we hold it, because whoever has it may use the GPU.
    """
    global last_quiet
    quiet, busy_looks, told = 0, 0, False
    need = 1 if time.time() - last_quiet < 20 else looks  # 1 if we have been watching all along
    while quiet < need:
        if (use := busy()) is None:
            return
        if use <= MOST:
            quiet, busy_looks = quiet + 1, 0
        else:
            quiet, busy_looks, need = 0, busy_looks + 1, max(need, 3)
        if busy_looks > fades:
            need = looks
            if not told:
                text = f"Something else uses {use}% of the GPU. Waiting until it's done, because "
                print(text + "times would be wrong.", flush=True)
                told = True
            if holding:
                let_go(holding)
                time.sleep(away)
                take(holding)
                busy_looks = 0
                continue
        if quiet < need:
            time.sleep(pause)
    last_quiet = time.time()


def quiet(looks=8, pause=2):
    """Does nothing else use the GPU? True too if we can't tell. Our own work needs a moment to
    fade, and a game has short breaks."""
    row = 0
    for _ in range(looks):
        if (use := busy()) is None:
            return True
        row = row + 1 if use <= MOST else 0
        if row == 3:
            return True
        time.sleep(pause)
    return False


def undisturbed(timing, chip=None):
    """Run timing() on a quiet GPU, and again if another program turns up before it ends. How busy
    the GPU is says nothing about the NPU, so there it just runs."""
    global last_quiet
    if chip == "NPU":
        return timing()
    while True:
        wait_for_quiet()
        result = timing()
        if quiet():
            last_quiet = time.time()
            return result
        print("Something else started using the GPU, so these times don't count.", flush=True)


def average(speedups):
    return math.exp(sum(map(math.log, speedups.values())) / len(speedups))


# ---- compiler -> agent


def report(name, found, passes, before_ms):
    """Where the time goes, in a form an agent (or a person) can act on."""
    total = sum(s["ms"] for s in found)
    slowest = max(found, key=lambda s: s["ms"])
    text = f"# Compiler report: `{name}`\n\n"
    text += f"{plain_at_start()} takes {before_ms:.2f} ms, and with our passes {total:.2f} ms.\n\n"
    text += "| Step | Time | Share | Passes that changed it |\n|---|---|---|---|\n"
    text += rows(found, total)
    return text + slowest_code(slowest, passes)


def plain_at_start():
    plain = compilers.now().plain
    return plain[0].upper() + plain[1:]


def rows(found, total):
    text = ""
    for i, s in enumerate(found, 1):
        by, times = ", ".join(s["passes"]) or "none", f" x {s.get('count')}" * ("count" in s)
        text += f"| {i}. `{s['name']}`{times} | {s['ms']:.3f} ms | {s['ms'] / total:.0%} | {by} |\n"
    return text


def slowest_code(slowest, passes, longest=9000):
    asleep = [p for p in passes if p not in slowest["passes"]]
    text = f"\nThe slowest step is `{slowest['name']}`. These passes left it alone: "
    text += f"{', '.join(asleep) or 'none'}.\n\nIts code"
    code = slowest["code"]
    if len(code) > longest:
        start, end = code[: longest * 2 // 3], code[-longest // 3 :]
        code = f"{start}\n\n... {len(code) - longest} characters left out ...\n\n{end}"
    return f"{text}:\n\n```\n{code}\n```\n"


def shown(path):
    """A path the way the agent sees it. AGENT_ON_WINDOWS is for agents outside of WSL."""
    if not os.environ.get("AGENT_ON_WINDOWS"):
        return str(path)
    done = subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def report_model(name, chip, passes, plain, now, sizes, reading, writing, chunk):
    """The same for a whole language model. plain and now are tokens per second."""
    text = f"# Compiler report: `{name}`, a whole language model\n\n"
    text += (
        "`models.py` builds and times it. The model's own code is tinygrad's `llm/model.py`.\n\n"
    )
    text += "| Tokens per second | plain tinygrad | with our passes |\n|---|---|---|\n"
    text += f"| Reading a prompt that fills whole chunks | {plain['read']} | {now['read']} |\n"
    text += f"| Reading one that doesn't | {plain['short']} | {now['short']} |\n"
    text += f"| Writing an answer | {plain['write']} | {now['write']} |\n\n"
    text += "A prompt is read a number of tokens at once, and the fastest number counts. Now:\n\n"
    text += sizes + "\n"
    for title, found, whole in (
        (f"Reading {chunk} tokens at once", reading, chunk * 1000 / now["read"]),
        ("Writing a token", writing, 1000 / now["write"]),
    ):
        total = sum(s["ms"] for s in found)
        found = sorted(found, key=lambda s: -s["ms"])
        text += f"## {title}\n\nEvery kernel timed alone, slowest first. Together they take "
        text += f"{total:.1f} ms, and the whole step takes {whole:.1f} ms. The rest is mostly "
        text += f"starting {sum(s['count'] for s in found)} kernels, which the times leave out.\n\n"
        text += (
            "| Kernel, x how often | Time | Share | Passes that changed it |\n|---|---|---|---|\n"
        )
        text += rows(found[:40], total) + slowest_code(found[0], passes, 6000) + "\n"
    return text


def report_broken(broken):
    """The checks that the current passes fail, for {chip: what is wrong}."""
    text = (
        "# Compiler report: some checks fail\n\nThese are failures of the passes you're getting. "
    )
    text += "`checks.py` has the programs. Without passes, all of them are right.\n"
    for chip, problems in broken.items():
        text += f"\n**{chip}**, {len(problems)} checks:\n\n"
        text += "".join(f"- {' '.join(p.split())[:400]}\n" for p in problems[:20])
        text += f"- ... and {len(problems) - 20} more\n" * (len(problems) > 20)
    return text


def or_model(name):
    import models

    return OR_MODEL.format(
        name=name, long=f"{models.PROMPT:,}", short=models.SHORT, guard=models.GUARD
    )


def best_gain(record):
    """How much faster a hand-in made something, at best."""
    model = record.get("model_result")
    found = [*record.get("speedup", {}).values(), *(gains(model["ms"]).values() if model else [])]
    return max(found, default=0)


def hand_off(
    run,
    chip,
    name,
    text,
    setup,
    passes_from,
    lessons=HERE / "lessons.md",
    more=None,
    almost=None,
    earlier=(),
):
    """Make the agent's folder. It gets copies, so nothing it does there can break the compiler.

    almost: (folder, record) of the best change to these same passes that was sent back.
    earlier: the same for every try, when there is something to repair. One may be half right.
    """
    run.mkdir(parents=True, exist_ok=True)
    folder = run / f"handoff-{len(list(run.glob('handoff-*'))) + 1:02}"
    left = sorted(run.glob("handoff-*/lesson.md"))
    left = left[-1].with_name("not-accepted") if left else folder / "not-accepted"
    tries, hears_back, gets_lessons = SETUPS[setup]
    folder.mkdir()
    shutil.copytree(passes_from, folder / "passes")
    shutil.copytree(passes_from, folder / "before")
    compiler = compilers.now()
    for file in ("compiler.py", "programs.py", "measure.py", "checks.py", "models.py", "npu.py"):
        if (compiler.folder / file).exists():
            shutil.copy(compiler.folder / file, folder)
    shutil.copy(HERE / "judging.py", folder)
    memory = "- `lessons.md`: what earlier agents learned. Read it before you plan anything.\n"
    if gets_lessons:
        shutil.copy(lessons, folder / "lessons.md")
    if almost and gets_lessons:
        shutil.copytree(almost[0], folder / "almost", ignore=shutil.ignore_patterns("__pycache__"))
        said = f"{almost[1]['idea']}\n\n{almost[1]['reason']}\n{almost[1].get('kernels', '')}\n"
        (folder / "almost.md").write_text(said, encoding="utf-8")
        memory += ALMOST
    if left.is_dir() and gets_lessons:
        shutil.copytree(left, folder / "not-accepted")
        memory += LEFT
    if earlier and gets_lessons:
        for i, (tried, record) in enumerate(earlier, 1):
            to = folder / "earlier" / f"{i}"
            shutil.copytree(tried, to, ignore=shutil.ignore_patterns("__pycache__"))
            said = f"{record.get('idea', '')}\n\n{record['reason']}\n"
            (to / "sent-back.md").write_text(said, encoding="utf-8")
        memory += EARLIER
    (folder / "report.md").write_text(text, encoding="utf-8")
    job = dict(chip=chip, program=name, setup=setup, tries=tries, hears_back=hears_back)
    job |= dict(compiler=os.environ.get("COMPILER", "tinygrad"))
    job |= more or {}
    (folder / "job.json").write_text(json.dumps(job))
    prompt = (compiler.folder / "prompt.md").read_text(encoding="utf-8")
    back = f"You can hand in {tries} times. If it isn't accepted, you hear exactly why."
    python = os.environ.get("AGENT_PYTHON", "python")
    fill = dict(source=shown(compiler.source()), chip=CHIPS[chip], folder=shown(folder))
    fill |= dict(command=f"{python} {HERE}/improve.py", inside=folder)
    fill |= dict(lessons=memory if gets_lessons else "", program=name)
    fill |= dict(back=back if hears_back else "You can hand in once, and won't hear how it did.")
    repair = "**First job: repair.** The passes you're getting fail some checks, and `report.md` "
    repair += "lists them. Fix the cause in the passes. This time a hand-in is accepted when every "
    repair += (
        f"check passes and no program gets slower than {compiler.plain}. It may cost speed, but "
    )
    repair += "keep as much as you can.\n\n"
    fill |= dict(or_model=or_model(job["model"]) if job.get("model") else "")
    family = job.get("family")
    fill |= dict(
        judged=f"{family} programs (`FAMILIES` in `{'npu' if chip == 'NPU' else 'programs'}.py`)"
        if family
        else "practice programs"
    )
    fill |= dict(minutes=30 if job.get("model") else 10)
    can_look = LOOK.format(looks=LOOKS, **fill) if hears_back and chip != "NPU" else ""
    fill |= dict(look=can_look, ask=ask.about(**fill) if hears_back else "")
    fill |= dict(repair=repair if job.get("broken") else "")
    (folder / "prompt.md").write_text(prompt.format(**fill), encoding="utf-8")
    return folder


def decision(folder):
    path = folder / "decision.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ---- agent -> compiler


def test(passes, before, family=None):
    """Time a set of passes on the current chip. Runs in its own process.

    With a family from programs.py, its programs count. All others that we time are only timed if
    their code changed, to see that they don't get slower."""
    import compiler
    import measure
    import programs

    new, old = compiler.saved(passes), compiler.saved(before)
    result = {}
    counts = programs.FAMILIES[family] if family else programs.PRACTICE
    for name, (fn, shapes) in (counts | programs.PRACTICE | programs.ALL_FAMILIES).items():
        same = measure.same_code(fn, shapes, old, new)
        if same and name not in counts:
            continue
        ways = {"before": old, "after": new, "plain": []}
        if compilers.now().name != "tinygrad":
            ways["same code"] = None  # without passes. `plain` may be a faster way to write it
        ms, faster = measure.measure(fn, shapes, ways)
        if same:  # then any difference is noise
            ms["after"], faster["after"] = ms["before"], 1
        # Runs next to each other had the same clocks, so their ratio says more than two medians.
        result[name] = {k: round(v, 4) for k, v in ms.items()} | dict(
            gain=round(faster["after"], 4), counts=name in counts
        )
    print("RESULT " + json.dumps(result))


def check_on(chip, passes, seed, enough=None):
    """Every check in checks.py. Returns a parts.Checked."""
    if chip == "NPU":
        extra = ["--check", "--random", str(RANDOM), "--seed", str(seed)]
        done = on_npu(["--passes", str(passes), *extra])
        output = done.stdout.splitlines()
        count = [int(x.split()[1]) for x in output if x.startswith("CHECKED ")]
        problems = [x.removeprefix("WRONG  ") for x in output if x.startswith("WRONG  ")]
        if not count:
            problems.append(f"It crashed:\n{done.stderr[-2000:]}")
        skipped = [x.removeprefix("SKIP   ").split(": ")[0] for x in output if x[:5] == "SKIP "]
        return Checked(sum(count), problems, skipped)  # npu.py can't translate these
    import checks

    known = getattr(checks, "CANT_RUN", {}).get(chip, ())
    return checks.in_parallel(chip, passes, RANDOM, seed, enough=enough, known=known)


def on_npu(arguments):
    command = [sys.executable, str(HERE / "npu.py"), *arguments]
    env = os.environ | {"DEV": host("NPU")}
    return subprocess.run(command, cwd=HERE, env=env, capture_output=True, text=True, timeout=3600)


def check_all(chips, passes, seed, enough=None):
    """check_on for every chip at once. A busy computer only makes times worse, not answers."""
    with futures.ThreadPoolExecutor() as pool:
        found = pool.map(lambda chip: check_on(chip, passes, seed, enough), chips)
        return dict(zip(chips, found, strict=True))


def time_on(chip, after, before, family=None):
    """Run test() on a chip, in a new process. Returns the times, or what went wrong."""
    command = [sys.executable, __file__, "test", str(after), str(before)]
    command += [family] if family else []
    env = os.environ | {"DEV": chip}
    settings = dict(cwd=HERE, env=env, capture_output=True, text=True, timeout=900)
    try:
        if chip == "NPU":
            command = ["--passes", str(after), "--test", str(before)]
            command += ["--family", family] if family else []
            done = undisturbed(lambda: on_npu(command), chip)
        else:
            done = undisturbed(lambda: subprocess.run(command, **settings))
    except subprocess.TimeoutExpired:
        return None, "Stopped after 15 minutes."
    output = (done.stdout + done.stderr).splitlines()
    found = [json.loads(x[7:]) for x in output if x.startswith("RESULT ")]
    if found:
        return found[0], None
    return None, "\n".join(x for x in output if not x.startswith("compiling"))[-3000:]


def gains(times):
    return {name: t.get("gain") or t["before"] / t["after"] for name, t in times.items()}


def counted(times):
    """Without the programs that only have to stay as fast as they were."""
    return {name: t for name, t in times.items() if t.get("counts", True)}


def time_well(chip, after, before, family=None):
    """time_on, and MORE fresh starts if it's a close call. Returns (times, problem, every start).

    A whole start can be off by a few percent, so one start can't settle a close call. Here the
    median of all of them counts. Timing it again and forgetting the first would leave it to luck.
    """
    starts = []
    for i in range(1 + MORE):
        times, problem = time_on(chip, after, before, family)
        if times is None:
            return None, problem, starts
        starts.append(times)
        if i == 0 and not too_close(times):
            break
    middle = {
        name: {k: round(statistics.median(s[name][k] for s in starts), 4) for k in t}
        for name, t in starts[0].items()
    }
    return middle, None, starts


def too_close(times):
    """Is a result within timing noise of a limit, on either side?"""
    found = gains(times)
    near = any(abs(g - SLOWEST) <= NOISE for g in found.values())
    # A model's gains count alone.
    counts = found.values() if "read" in found else [average(gains(counted(times)))]
    return near or any(abs(g - FASTER) <= NOISE for g in counts)


def near_slowest(times):
    return any(abs(g - SLOWEST) <= NOISE for g in gains(times).values())


def judge(work, after=None):
    """Try the agent's passes on every chip they are for. Returns a record of what happened."""
    after, before = after or work / "passes", work / "before"
    job = json.loads((work / "job.json").read_text())
    here, broken = job.get("chips", list(CHIPS)), job.get("broken", [])
    texts = {}
    for name in {p.name for folder in (before, after) for p in folder.glob("*.py")}:
        both = [folder / name for folder in (before, after)]
        texts[name] = [p.read_text(encoding="utf-8") if p.exists() else "" for p in both]
    changed = {f: t for f, t in texts.items() if t[0] != t[1]}
    touched = dict(changed)
    # A pass can use code from another pass, so then it changes too, maybe on another chip.
    for _ in texts:
        for f, t in texts.items():
            if any(Path(name).stem in side for name in touched for side in t):
                touched = touched | {f: t}
    chips = [c for c in CHIPS if any(f'"{c}"' in side for t in touched.values() for side in t)]
    missing = [c for c in chips if c not in here]
    chips = [c for c in CHIPS if c in here and changed and (c in chips or c in broken)]
    record = dict(changed=sorted(changed), chips={}, lines=[lines(before), lines(after)])
    record["not_checked_on"] = missing  # chips this computer doesn't have
    if not changed:
        reason = "No pass was added, changed or removed."
        return record | dict(accepted=False, kind="no change", reason=reason)
    if not chips:
        reason = "The change is only for chips this computer doesn't have."
        return record | dict(accepted=False, kind="no change", reason=reason)
    seed = job.get("seed", random.randrange(10**6))
    record["checks"] = dict(first_random_program=seed, count={}, skipped={})
    # Right answers first. Speed doesn't matter without them. After 8 problems it's clear enough.
    found = {c: Checked(*x) for c, x in check_all(chips, after, seed, enough=8).items()}
    for chip, (count, problems, skipped, _) in found.items():
        record["checks"]["count"][chip], record["checks"]["skipped"][chip] = count, skipped
        if problems:
            shown = "\n".join(problems[:8])
            many = f"{len(problems)} checks" if len(problems) < 8 else "8 checks or more"
            reason = f"Wrong on {chip} in {many} (see checks.py):\n{shown}"
            if chip not in broken and (old := also_before(chip, before, seed, problems)):
                record["wrong_before"] = {chip: old}
                new_job = job | dict(broken=[*broken, chip], seed=seed, tries=job["tries"] + 1)
                new_job["found_late"] = [*job.get("found_late", []), chip]
                (work / "job.json").write_text(json.dumps(new_job, indent=1))
                reason += BEFORE.format(names="\n".join(old))
            return record | dict(accepted=False, kind="wrong answers", reason=reason)
    if waiting := {c: x.waiting for c, x in found.items() if x.waiting}:
        record["checks"]["waiting"] = waiting
        if waits := job.get("waits", 2):
            (work / "job.json").write_text(
                json.dumps(job | dict(waits=waits - 1, tries=job["tries"] + 1, seed=seed), indent=1)
            )
        some = "\n".join(f"{c}: {x}" for c, names in waiting.items() for x in names[:8])
        reason = WAITS.format(count=sum(map(len, waiting.values())), names=some)
        return record | dict(accepted=False, kind="waits", reason=reason)
    for chip in chips:
        give_way()
        times, problem, starts = time_well(chip, after, before, job.get("family"))
        if len(starts) > 1:
            record.setdefault("starts", {})[chip] = starts
        if times is None:
            reason = f"It failed on {chip}:\n{problem}"
            return record | dict(accepted=False, kind="crashed", reason=reason)
        record["chips"][chip] = times
    model = {}
    if job.get("model") and job["chip"] in chips:
        import models

        give_way()
        both, known = {"before": before, "after": after}, {"before": job["model_sizes"]}
        about = (job["chip"], job["model"], both, known)
        times, problem, sizes, runs = models.compare(*about, close=too_close)
        record["model_runs"] = runs
        if times is None:
            reason = f"{job['model']} failed on {job['chip']}: {problem}"
            return record | dict(accepted=False, kind="crashed", reason=reason)
        model = {w: t | dict(plain=job["model_plain"][w]) for w, t in times.items()}
        record["model_result"] = dict(ms=model, sizes=sizes["after"])
        record["tokens_per_second"] = models.per_second(model)
        if job["model"] != models.GUARD:  # a gain there doesn't count, only a loss
            give_way()
            both |= {"plain": None} if broken else {}
            about = (job["chip"], models.GUARD, both)
            guard, problem, sizes, runs = models.compare(*about, close=near_slowest)
            record["guard_runs"] = runs
            if guard is None:
                reason = f"{models.GUARD} failed on {job['chip']}: {problem}"
                return record | dict(accepted=False, kind="crashed", reason=reason)
            record["guard_result"] = dict(ms=guard, sizes=sizes["after"])
    results = record["chips"]
    record["speedup"] = {c: round(average(gains(counted(t))), 4) for c, t in results.items()}
    record["over_plain"] = {
        c: round(average({p: t["plain"] / t["after"] for p, t in counted(times).items()}), 4)
        for c, times in results.items()
    }
    rows = [(c, p, t, gains(r)[p]) for c, r in results.items() for p, t in r.items()]
    rows += [(job["chip"], models.NAMES[w], t, gains(model)[w]) for w, t in model.items()]
    guard = record.get("guard_result", {}).get("ms", {})
    rows += [
        (job["chip"], f"{models.GUARD}, {models.NAMES[w]}", t, gains(guard)[w])
        for w, t in guard.items()
    ]
    slower = [
        f"{p} on {c}: {gain:.3f}x, and the limit is {SLOWEST}x"
        for c, p, t, gain in rows
        # A repair may cost time. The speed of wrong answers isn't the bar. The bar is what people
        # get for the same code without passes, and not a faster way to write it.
        if gain < SLOWEST
        and (
            not broken
            or t.get("same code", t.get("plain", t["before"])) / t["after"] < SLOWEST
            or (c in job.get("found_late", []) and not repaired_in(c, p, before, changed))
        )
    ]
    table = "\n".join(
        f"{c:5}{p:24}{t['before']:8.2f} ms -> {t['after']:.2f} ms  {gain:.3f}x"
        for c, p, t, gain in rows
    )
    best, worst = max(record["speedup"].values()), min(record["speedup"].values())
    best = max(best, *gains(model).values()) if model else best
    saves = record["lines"][0] - record["lines"][1] >= FEWER and worst >= 0.99
    if slower:
        kind, reason = "slower", f"Something got slower: {', '.join(slower)}."
    elif best >= FASTER or saves:
        kind, reason = "accepted", "Accepted."
    elif broken:
        kind, reason = "accepted", "Accepted: every check passes now."
    else:
        kind = "too little gain"
        reason = f"Not enough gain: {best:.3f}x on average, and it needs {FASTER}x."
        if model:
            reason = f"Not enough gain: {best:.3f}x at best, and it needs {FASTER}x on average for "
            reason += "the practice programs, or for the model's reading or writing."
    return record | dict(accepted=kind == "accepted", kind=kind, reason=f"{reason}\n{table}")


def new_kernels(old, new, most=8):
    """Which kernels a change replaced, and by what. Kernels with the same code are left out."""

    def by_code(steps):
        found = {}
        for s in steps:
            key = s["name"], s["code"], str(s.get("lanes"))
            one = found.setdefault(key, dict(name=s["name"], ms=0, count=0))
            one["ms"] += s["ms"]
            one["count"] += s.get("count", 1)
        return found

    old, new = by_code(old), by_code(new)
    gone = [x for key, x in old.items() if key not in new]
    come = [x for key, x in new.items() if key not in old]
    if not gone and not come:
        return "No kernel changed."
    text = []
    for title, found in (("Before", gone), ("After", come)):
        text.append(f"{title}, {sum(x['ms'] for x in found):.3f} ms together:")
        for x in sorted(found, key=lambda x: -x["ms"])[:most]:
            text.append(f"  {x['ms']:8.3f} ms  {x['name']} x {x['count']}")
        if len(found) > most:
            text.append(f"  and {len(found) - most} faster ones")
    return "\n".join(text)


def most_changed(times, otherwise):
    """The program whose time changed most, or `otherwise` if no change is above the noise."""
    by = {name: abs(math.log(x["gain"])) for name, x in times.items()}
    most = max(by, key=by.get, default=otherwise)
    return most if by.get(most) else otherwise


BEFORE = """

These were wrong before you changed anything, so a mistake was already in the passes you got:
{names}
Please repair it too. That may cost time: a program that the repaired pass works on isn't compared
with its old speed, only with no passes at all. You get one more hand-in for it, and the next ones
see the same random programs."""


def also_before(chip, before, seed, problems):
    """Which of these checks fail with the passes from before the change too. New random programs
    can find a mistake that nobody knew of, and it isn't this agent's fault."""
    give_way()
    old = {checked(p) for p in check_on(chip, before, seed)[1]}
    return [name for p in problems if (name := checked(p)) in old]


def repaired_in(chip, program, before, changed):
    """Did a pass that the agent changed already work on this program? Otherwise a repair is no
    reason for it to get slower."""
    import loop

    output = before.parent / "steps.json"
    steps = undisturbed(lambda: loop.profile(chip, before, output, program), chip)[program]["steps"]
    output.unlink(missing_ok=True)
    at_work = {name for s in steps for name in s["passes"]}
    return bool(at_work & {Path(name).stem for name in changed})


def checked(problem):
    """The name of the check, without what went wrong in it."""
    what = r": (?=\d+ of |\d+ rows|it crashed|at worst|typically|in most)"
    return re.split(what, problem)[0]


def explain(folder, record):
    """Time the changed kernels one by one, so the agent can see what helped and what hurt."""
    import loop

    job = json.loads((folder / "job.json").read_text())
    sides = folder / "before", folder / f"try-{record['number']}"
    output, chip = folder / "steps.json", job["chip"]
    if job.get("model"):
        import models

        name, result = job["model"], record["model_result"]
        guard = record.get("guard_result")
        if guard and min(gains(guard["ms"]).values()) < SLOWEST <= min(
            gains(result["ms"]).values()
        ):
            name, result = models.GUARD, guard  # it's what the change made slower
        works = {int(c): r["read"] for c, r in result["sizes"].items() if "read" in r}
        chunk = min(works, key=works.get)
        about = name, chunk
        old, new = (
            undisturbed(lambda p=p: loop.profile_model(chip, p, output, *about)) for p in sides
        )
        parts = {f"{name}, reading {chunk} tokens at once": 0, f"{name}, writing a token": 1}
        found = {title: new_kernels(old[i], new[i]) for title, i in parts.items()}
    else:
        name = most_changed(record.get("chips", {}).get(chip, {}), job["program"])
        old, new = (
            undisturbed(lambda p=p: loop.profile(chip, p, output, name), chip) for p in sides
        )
        found = {name: new_kernels(old[name]["steps"], new[name]["steps"])}
    output.unlink()
    return "\n".join(
        f"\n{title}, kernels you changed, each timed alone.\n{x}" for title, x in found.items()
    )


def hand_in(folder):
    job = json.loads((folder / "job.json").read_text())
    if decision(folder):
        return "This handoff is finished. Stop here."
    if not (folder / "idea.txt").exists():
        return "First write your idea in idea.txt, as one plain line."
    history = folder / "tries.jsonl"
    with gpu():
        number = len(history.read_text().splitlines()) + 1 if history.exists() else 1
        kept = folder / f"try-{number}"
        shutil.rmtree(kept, ignore_errors=True)  # from a hand-in that was interrupted
        shutil.copytree(folder / "passes", kept)
        record = judge(folder, kept)
    idea = (folder / "idea.txt").read_text(encoding="utf-8").strip().splitlines()[0]
    record |= dict(number=number, idea=idea, time=time.strftime("%Y-%m-%d %H:%M:%S %z"))
    if record["kind"] in ("slower", "too little gain") and job["tries"] > number:
        try:
            with gpu():
                record["kernels"] = explain(folder, record)
        except (Exception, SystemExit) as problem:  # it's only extra help, so the verdict stays
            print(f"The changed steps can't be shown: {problem!r}", file=sys.stderr)
    with open(history, "a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
    return reply(folder, record)


def look(folder, words, chip=None):
    """Show an agent one check or program with its passes, see look.py. It judges nothing."""
    job, history = json.loads((folder / "job.json").read_text()), folder / "looks.jsonl"
    if decision(folder):
        return "This handoff is finished. Stop here."
    chip = chip or job["chip"]
    if chip == "NPU" or chip not in job.get("chips", list(CHIPS)):
        return f"You can't look at a kernel on {chip}."
    number = len(history.read_text(encoding="utf-8").splitlines()) + 1 if history.exists() else 1
    if number > LOOKS:
        return "No more looks. You can still hand in."
    command = [
        sys.executable,
        str(compilers.now().folder / "look.py"),
        str(folder / "passes"),
        words,
    ]
    with gpu():
        try:
            done = subprocess.run(
                command,
                cwd=HERE,
                env=os.environ | {"DEV": chip},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=240,
            )
            text = done.stdout
        except subprocess.TimeoutExpired as problem:
            text = f"{(problem.stdout or b'').decode(errors='replace')}\nStopped after 4 minutes."
    text = "\n".join(x for x in text.splitlines() if not x.startswith("compiling"))
    if len(text) > LOOK_LENGTH:
        half = LOOK_LENGTH // 2
        text = (
            f"{text[:half]}\n[... {len(text) - 2 * half} characters left out ...]\n{text[-half:]}"
        )
    with open(history, "a", encoding="utf-8") as file:
        file.write(json.dumps(dict(number=number, chip=chip, words=words, saw=text)) + "\n")
    return f"{text}\n\n{LOOKS - number} looks left. A look proves nothing: only a hand-in counts."


def reply(folder, record):
    """What the agent hears. The round ends if the change was accepted or no tries are left."""
    job = json.loads((folder / "job.json").read_text())
    left = job["tries"] - record["number"]
    if record["accepted"] or left <= 0:
        finish(folder, record)
    if not job["hears_back"]:
        return "Received. That was your one hand-in, so you're done."
    if record["accepted"]:
        return record["reason"]
    then = f"You can hand in {left} more times." if left else "No more tries."
    return "\n".join(x for x in (record["reason"], record.get("kernels"), then) if x)


def finish(folder, record):
    job = json.loads((folder / "job.json").read_text())
    text = json.dumps(record | dict(handoff=folder.name, **job), indent=1)
    with (
        contextlib.suppress(FileExistsError),
        open(folder / "decision.json", "x") as file,
    ):
        file.write(text + "\n")  # the first decision counts, also if a late hand-in comes after it


def again(folder, why, number=None):
    """Judge a hand-in once more, if its times were disturbed or a check was wrong. The last one,
    or an earlier one by its number. What was said the first time is kept."""
    if (folder / "round.json").exists():
        raise SystemExit("This round is closed. It's too late to judge it again.")
    path = folder / "tries.jsonl"
    before = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    last = before.pop((number or len(before)) - 1)
    with gpu():
        record = judge(folder, folder / f"try-{last['number']}")
    record |= {k: last[k] for k in ("number", "idea", "time")}
    record["judged_before"] = dict(why=why, **{k: v for k, v in last.items() if k not in record})
    record["judged_before"] |= {k: last[k] for k in ("accepted", "kind", "reason")}
    lines = "".join(json.dumps(x) + "\n" for x in [*before, record])
    path.write_text(lines, encoding="utf-8")
    (folder / "decision.json").unlink(missing_ok=True)
    human(folder.parent, f"judged {folder.name}, hand-in {last['number']}, again: {why}")
    return f"Hand-in {last['number']} was judged again: {why}.\n{reply(folder, record)}"


def human(run, what, skip=None):
    note = dict(time=time.strftime("%Y-%m-%d %H:%M:%S %z"), what=what)
    if skip:
        note["skip"] = skip  # see should_stop in loop.py
    with open(run / "human.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps(note) + "\n")


HIDDEN = ("held_out", "held-out", "llm/kernels", ".uir")  # agents aren't meant to read these


def used(folder, tokens, transcript=None, hidden=()):
    """Note what an agent used, after it finished: the tokens, and any look at hidden files."""
    note = dict(tokens=tokens, time=time.strftime("%Y-%m-%d %H:%M:%S %z"))
    if transcript:
        import loop

        if not looked(transcript, [""]):  # every call has "" in it
            raise SystemExit(f"There are no tool calls in {transcript}. Is it the right file?")
        note |= dict(transcript=loop.tokens_in([transcript]), looked=looked(transcript, hidden))
        note |= dict(made_with=loop.made_with([transcript]))
        for call in note["looked"]:
            print(f"It may have looked at something hidden: {call}")
    (folder / "used.json").write_text(json.dumps(note, indent=1) + "\n", encoding="utf-8")


def watch(folder, transcript, most, every=20):
    """Wait until an agent is done or has to stop: too many new tokens, or another model than the
    one in AGENT_MODEL."""
    import loop

    while not (why := loop.stop_because(transcript, most, os.environ.get("AGENT_MODEL"))):
        if decision(folder) and (folder / "lesson.md").exists():
            return f"The round is decided. {loop.tokens_in([transcript])['tokens']:,} new tokens."
        time.sleep(every)
    return f"STOP THE AGENT: {why}"


def looked(transcript, hidden=()):
    """Every tool call that names a hidden file, from an agent's own transcript."""
    found = []
    for text in transcript.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            blocks = json.loads(text)["message"]["content"]
            calls = [b for b in blocks if b["type"] == "tool_use"]
        except (ValueError, KeyError, TypeError):
            continue
        for call in calls:
            asked = json.dumps(call["input"]).replace("\\\\", "/")
            if any(name in asked for name in (*HIDDEN, *hidden)):
                found.append(f"{call['name']} {asked[:300]}")
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hand-in").add_argument("folder", type=Path)
    c = commands.add_parser("look", help="see one check or program with an agent's passes")
    c.add_argument("folder", type=Path)
    c.add_argument("words")
    c.add_argument("--chip", choices=list(CHIPS))
    commands.add_parser("ask", help="is an idea always right?").add_argument("folder", type=Path)
    commands.add_parser("answer").add_argument("folder", type=Path)
    c = commands.add_parser("nothing")
    c.add_argument("folder", type=Path)
    c.add_argument("why")
    c = commands.add_parser("used", help="note an agent's token use")
    c.add_argument("folder", type=Path)
    c.add_argument("tokens", type=int, help="what your harness reports for it. -1 if unknown")
    c.add_argument("--transcript", type=Path, help="the agent's own log, to check what it read")
    c.add_argument("--hidden", nargs="*", default=[], help="more names it shouldn't have read")
    c = commands.add_parser("watch", help="wait until an agent has used too many tokens")
    c.add_argument("folder", type=Path)
    c.add_argument("transcript", type=Path)
    c.add_argument("--most", type=int, required=True)
    c = commands.add_parser("again", help="judge a hand-in again, after disturbed times")
    c.add_argument("folder", type=Path)
    c.add_argument("why")
    c.add_argument("--number", type=int, help="which hand-in. Default: the last one")
    c = commands.add_parser("human", help="note a step outside the loop, like a fix or a decision")
    c.add_argument("folder", type=Path)
    c.add_argument("what")
    c.add_argument("--skip", type=int, help="a round that shouldn't count as one without a gain")
    c = commands.add_parser("test")
    c.add_argument("passes")
    c.add_argument("before")
    c.add_argument("family", nargs="?")
    a = parser.parse_args()
    job = Path(a.folder) / "job.json" if "folder" in a else None
    found = json.loads(job.read_text(encoding="utf-8")) if job and job.exists() else {}
    compilers.use(found.get("compiler"))
    if a.command == "hand-in":
        print(hand_in(a.folder.resolve()))
    elif a.command == "look":
        print(look(a.folder.resolve(), a.words, a.chip))
    elif a.command == "ask":
        print(ask.ask(a.folder.resolve()))
    elif a.command == "answer":
        print(ask.answer(a.folder.resolve()))
    elif a.command == "nothing":
        finish(
            a.folder.resolve(),
            dict(accepted=False, kind="no idea", reason=f"Nothing worth doing: {a.why}"),
        )
    elif a.command == "used":
        used(a.folder.resolve(), a.tokens, a.transcript, a.hidden)
    elif a.command == "watch":
        print(watch(a.folder.resolve(), a.transcript, a.most))
    elif a.command == "again":
        print(again(a.folder.resolve(), a.why, a.number))
    elif a.command == "human":
        human(a.folder, a.what, a.skip)
    else:
        test(a.passes, a.before, a.family)
