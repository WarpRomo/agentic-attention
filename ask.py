"""Lets an agent ask whether an idea is always right, while it works on a pass.

It's off unless ASK_FOLDER names a folder. Someone or something else reads the questions there and
puts an answer next to each: answer.md, the text for the agent, and answer.json, {"verdict": ...}.

    python improve.py ask <its folder>      sends question.md and returns at once
    python improve.py answer <its folder>   waits for the answer for up to 8 minutes

An answer is advice. Only the checks and the timing decide about a hand-in. What the agent asked,
planned and saw, and its passes at that time, stay in questions/ in its folder.
"""

import json
import os
import shutil
import time
from pathlib import Path

MOST = 3  # questions per round. One that couldn't be read isn't counted
WAIT, POLL = 480, 2  # seconds
LONGEST = 200  # characters per line of the plan
PLAN = ("idea", "if proved", "if broken", "if not settled")
ABOUT = """
**You can ask if an idea is always right, or how far off rounding can make it,** up to {most} \
times together. Write `question.md` in your \
folder, then run `{command} ask {inside}`. It returns at once, so go on working, and get the \
answer with `{command} answer {inside}`. If it says "not yet", ask for it again later. The file \
starts with four lines of at most {longest} characters each:

    idea: the shortcut in one sentence
    if proved: what you'll do next
    if broken: what you'll do next
    if not settled: what you'll do next

After that comes one ```python block in this form, where NumPy's functions are there without an \
import. `before` is right by definition, and `after` is your shortcut:

    bits = 16                    # the chip's numbers: 16, 32 or 64
    zero_below = 2**-14          # smaller results become 0. May be left out
    error = 0.01                 # how far off an answer may be, next to the largest. Optional
    sizes = {{"n": 2048}}          # the largest size to try
    inputs = {{"score": ("n",), "hidden": ("n", bool)}}  # sizes, and bool or int if it's no number

    def applies(score, hidden): return True      # what your pass checks first. Optional
    def before(score, hidden): ...
    def after(score, hidden): ...

To ask how far off rounding can make a few steps, the block has this form instead. The answer is a \
limit for every input in the ranges, an input that is further off than `within`, or the step that \
couldn't be settled. A limit is for the worst case, so a large one doesn't mean the steps are bad:

    bits, sums = 16, 32          # the chip's numbers, and what it adds up in
    zero_below = 2**-14          # smaller results become 0. The NPU does this after exp and
                                 # divide and in sums of products, not after a single * + or -
    exp_error = 6.4e-4           # how far off exp is, next to the result. Measured on the NPU
    within = 0.02                # how far off is still fine. May be left out
    loops = {{"n": 256}}           # the most steps of each loop
    inputs = {{"x": (-4, 4, "n"), "w": (0, 1, "n")}}  # smallest, largest, and its loops

    def kernel(x, w): return total(square(x) * w, "n") / 256

It can use + - * / and exp, sqrt, abs, square, maximum(a, b), total(x, loop), top(x, loop) for the \
largest, and dot(x, y, loop) for a sum whose products aren't rounded first.

Answers come from simulated numbers, rounded after every step. "Broken" means broken there. The \
chip may round less, so it can still be right on the chip, and only running it there shows that.

The answer is advice: only a hand-in counts, and asking costs none. Your plan and what you do \
later are noted, and changing the plan is fine.
"""


def about(command, inside, **_):
    """What the prompt says about it. Nothing if it's off."""
    fill = dict(command=command, inside=inside, most=MOST, longest=LONGEST)
    return ABOUT.format(**fill) if os.environ.get("ASK_FOLDER") else ""


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S %z")


def plan_in(text):
    """The four lines, or what's wrong with the question."""
    top, found = text.split("```")[0], {}
    for line in top.splitlines():
        name, _, said = line.partition(":")
        if name.strip().lower() in PLAN:
            found[name.strip().lower()] = said.strip()
    for name in PLAN:
        if not found.get(name):
            return None, f"question.md needs a line that starts with `{name}:`."
        if len(found[name]) > LONGEST:
            return None, f"The line `{name}:` may have at most {LONGEST} characters."
    if text.count("```python") != 1:
        return None, "question.md needs exactly one ```python block."
    return found, None


def questions(folder):
    return sorted((folder / "questions").glob("*"), key=lambda p: int(p.name))


def verdict(asked):
    """What came back, or None if there's no answer yet."""
    path = Path(json.loads((asked / "asked.json").read_text())["sent_to"])
    if not (path / "answer.json").exists() or not (path / "answer.md").exists():
        return None
    try:
        return json.loads((path / "answer.json").read_text(encoding="utf-8"))["verdict"]
    except ValueError:
        return None  # it's being written right now


def ask(folder):
    if not (home := os.environ.get("ASK_FOLDER")):
        return "Asking is off in this run."
    if not (folder / "question.md").exists():
        return "First write question.md."
    text = (folder / "question.md").read_text(encoding="utf-8")
    plan, problem = plan_in(text)
    if problem:
        return f"{problem} It wasn't sent, and doesn't count."
    before = questions(folder)
    if before and verdict(before[-1]) is None:
        return "Your last question has no answer yet. Get that first."
    if sum(verdict(q) != "error" for q in before) >= MOST:
        return "No more questions. You can still hand in."
    number = len(before) + 1
    kept = folder / "questions" / str(number)
    skip = shutil.ignore_patterns("__pycache__")
    shutil.copytree(folder / "passes", kept / "passes", ignore=skip)
    (kept / "question.md").write_text(text, encoding="utf-8")
    sent = Path(home) / f"{folder.parent.name}-{folder.name}-{number}"
    note = dict(number=number, time=now(), plan=plan, sent_to=str(sent))
    (kept / "asked.json").write_text(json.dumps(note, indent=1) + "\n")
    half = sent.with_name(f".{sent.name}")
    half.mkdir(parents=True)
    (half / "question.md").write_text(text, encoding="utf-8")
    half.rename(sent)  # so nobody reads half a question
    return f"Question {number} was sent. Go on working, and get the answer with `answer`."


def answer(folder, wait=WAIT):
    asked = questions(folder)
    if not asked:
        return "You haven't asked anything."
    last, until = asked[-1], time.time() + wait
    while verdict(last) is None and time.time() < until:
        time.sleep(POLL)
    saw = [show(last, wording(last))]
    for old in asked[:-1]:  # an answer can be corrected after the agent has read it
        shown, text = old / "shown.md", wording(old)
        if not shown.exists() or shown.read_text(encoding="utf-8") != text:
            saw.append(f"Question {old.name} has an answer you haven't seen:\n{show(old, text)}")
    return "\n\n".join(saw)


def wording(asked):
    """The answer as the agent gets to see it, or None if there is none yet."""
    if (found := verdict(asked)) is None:
        return None
    sent = Path(json.loads((asked / "asked.json").read_text())["sent_to"])
    text = (sent / "answer.md").read_text(encoding="utf-8")
    if found == "error":
        text += "\nThis question couldn't be answered as it was written, so it doesn't count."
    return text


def show(asked, text):
    """Notes down what the agent sees, and when."""
    found = verdict(asked) if text else None
    if text:
        (asked / "shown.md").write_text(text, encoding="utf-8")
    text = text or "Not yet. Go on working and ask for the answer again later."
    with open(asked / "answers.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps(dict(time=now(), verdict=found, saw=text)) + "\n")
    return text
