"""Write docs/archive/agent-notes.md: every hand-in, its verdict, and what the agents wrote.

    python ideas.py                          from the runs in results/
    python ideas.py <run>/results.json ...   from other runs

Results come from the loop's own records. The rest is what each agent wrote in its lesson. Its
sentences are sorted by their wording: what it reports, what it only guesses, what it didn't try.
Guesses and remarks on waiting stay in the logs. docs/IDEAS.md is the page for readers.
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# in the order they ended
RUNS = ["long-run.json", "repair.json", "qwen.json", "masks.json", "npu.json", "npu-repair.json"]
RUNS += ["cache-repair.json", "npu-qwen.json", "npu-softmax.json", "qwen-gap.json"]
RUNS += ["cache-round.json", "npu-softmax-repair.json", "pytorch-sigmoid.json"]
RUNS += ["pytorch-vision.json", "jax-round.json"]
MORE = {  # for the title, where the target alone doesn't say enough
    "npu-softmax.json": "softmax on the NPU",
    "npu-softmax-repair.json": "softmax on the NPU",
    "qwen-gap.json": "the ten llama.cpp rounds",
    "pytorch-sigmoid.json": "in PyTorch",
    "pytorch-vision.json": "in PyTorch",
    "jax-round.json": "in JAX",
}
CHIPS = {"CL": "Intel GPU", "CUDA": "NVIDIA GPU", "CPU": "CPU", "NPU": "Intel NPU"}
OPEN = re.compile(r"not tried|not done|still (open|slow)|also open|untested|nobody has tuned", re.I)
GUESS = re.compile(
    r"\bguess|not measured|probably|from reading the code|seems?\b|not known|don't know|may be",
    re.I,
)
WAITS = re.compile(r"^(One look|Looks|Hand-ins) (took|take)\b")  # how long a command ran
KINDS = {"told": "The agent reports", "guess": "Only its guess", "open": "Not tried, or still open"}


def sort_lesson(lesson):
    """{told, guess, open: sentences}. A sentence belongs with the one before it in its bullet,
    unless its own words say otherwise."""
    found = {kind: [] for kind in KINDS}
    for bullet in lesson.splitlines():
        kind = "told"
        for part in re.split(r"(?<=[.!?]) +(?=[A-Z`*])", bullet.strip(" -")):
            kind = "open" if OPEN.search(part) else "guess" if GUESS.search(part) else kind
            if part and not WAITS.match(part):
                found[kind].append(part)
    return found


def measured(one):
    """What a try did to speed, from the loop's own timing."""
    says = []
    for what, speed in (one.get("tokens_per_second") or {}).items():
        old, new = speed["before"], speed["after"]
        says.append(f"{what}s {new / old:.2f}x ({old:.0f} to {new:.0f} tokens/s)")
    gains = {c: x for c, x in (one.get("speedup") or {}).items() if x}
    if gains and not says:
        says = [f"{x:.2f}x on {CHIPS[c]}" for c, x in gains.items()]
    return ", ".join(says) or "not timed"


def table(rounds):
    rows = ["| Round | Working on | Idea | Result | Measured |", "|---|---|---|---|---|"]
    for r in rounds:
        chip = r.get("reported_chip")
        target = r.get("target") or f"{r['reported_program']}, {CHIPS[chip]}"
        for t in r["tries"] or [r]:
            why = t["reason"].splitlines()[0]
            result = "kept" if t["accepted"] else f"sent back: {why}"
            idea = t.get("idea") or "no idea worth trying"
            row = [r["round"], target, idea, result, measured(t)]
            rows.append("| " + " | ".join(str(x).replace("|", "/") for x in row) + " |")
            if first := t.get("judged_before"):
                says = f"judged again: {first['why']}. First: {measured(first)}"
                rows.append(f"| {r['round']} | {target} | (same) | {says} | |")
    return rows


def run(path):
    found = json.loads(path.read_text(encoding="utf-8"))
    if "total" in found:
        target, people = found["rounds"][0]["target"], len(found["human_steps"])
        title = "Repairing broken checks" if target == "broken checks" else target
        by = "the user's own coding agent" if found["agent"] == "harness" else found["agent"]
        how = "The loop picked the work, wrote the prompts and judged every hand-in. "
        how += f"The agents were {by}. Steps outside the loop: {people}."
    else:
        how, title = (
            f"The main Claude Code session started each round. {found['notes'][0]}",
            "The first four rounds",
        )
    if path.name in MORE:
        title += f", {MORE[path.name]}"
    if "note" in found:
        how += f"\n\n**Note:** {found['note']}"
    lines = [f"## {title}", "", how, "", *table(found["rounds"]), ""]
    for r in found["rounds"]:
        sorted_ = sort_lesson(r.get("lesson", ""))
        if not any(sorted_.values()):
            continue
        lines += [f"**Round {r['round']}**", ""]
        said = {k: " ".join(sorted_[k]) for k in ("told", "open") if sorted_[k]}
        lines += [f"- *{KINDS[k]}:* {text}" for k, text in said.items()]
        lines.append("")
    return lines


def main():
    paths = [Path(x) for x in sys.argv[1:]] or [HERE / "results" / x for x in RUNS]
    lines = [
        "# Archive: every hand-in, and the agents' notes",
        "",
        "**This is raw material, not documentation.** [IDEAS.md](../IDEAS.md) sums it up.",
        "`python ideas.py` writes this page from the logs in [results/](../../results).",
        "",
    ]
    lines += ["The tables are what the loop measured. Below each one are the notes that the agent"]
    lines += ["left for the next agent, in its own words. They describe the code at that time."]
    lines += ["Sentences that were only guesses are left out, and are in the logs.", ""]
    lines += [
        "**Machine:** GPUs: the one built into an Intel Core Ultra 7 255HX, and an NVIDIA RTX"
    ]
    lines += ["5060 Laptop. NPU: the one in the same Intel chip.", ""]
    for path in paths:
        if path.exists():
            lines += run(path)
    text = "\n".join(lines).rstrip() + "\n"
    (HERE / "docs" / "archive" / "agent-notes.md").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
