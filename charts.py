"""Draw the README's charts and tables from the files in results/. Needs nothing but Python.

python charts.py
"""

import html
import json
import math
import statistics
from pathlib import Path

import picture

RESULTS = Path(__file__).resolve().parent / "results"
INK, SOFT, GRID, PAGE = "#191919", "#666666", "#e7e7e7", "#ffffff"
CHIPS = {"intel": ("Intel GPU", "#257de0"), "nvidia": ("NVIDIA GPU", "#f47230")}
FAINT, LIGHT = "#ececec", "#cfc9ee"
DARK = {FAINT: "#262c34", LIGHT: "#4a4470", INK: "#efefef"}  # for the pictures of ideas
WAYS = ("plain", "ours", "torch")
STEPS = {
    "1-by-hand": ("start", ""),
    "2-first-agents": ("first", "agents"),
    "3-merged": ("merged", ""),
    "4-round-1": ("round 1", "one kernel"),
    "5-round-2": ("round 2", "skip masked"),
    "6-round-3": ("round 3", "trim"),
    "7-round-4": ("round 4", "uneven sizes"),
}


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def timings(chip, ending=""):
    """Times per program: the median over all repeat starts."""
    runs = [run["fast"] for run in load("repeat" + ending)[chip]]
    return {
        name: {w: statistics.median(run[name][w] for run in runs) for w in WAYS} for name in runs[0]
    }


def average(values):
    values = list(values)
    return math.exp(sum(map(math.log, values)) / len(values))


def text(x, y, words, color=INK, size=13, anchor="start", weight="normal"):
    style = f'fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}"'
    return f'<text x="{x:.1f}" y="{y:.1f}" {style}>{words}</text>'


def box(x, y, w, h, color):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2" fill="{color}"/>'


def line(x1, y1, x2, y2, color, width=1.0, more=""):
    ends = f'x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"'
    return f'<line {ends} stroke="{color}" stroke-width="{width}" {more}/>'


def save(name, width, height, parts):
    head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
    head += 'font-family="system-ui, sans-serif">'
    parts = [
        head,
        f'<rect width="{width}" height="{height}" fill="{PAGE}"/>',
        *parts,
        "</svg>",
    ]
    (RESULTS / name).write_text("\n".join(parts) + "\n", encoding="utf-8", newline="\n")


def speed():
    """Every program: how much faster than plain tinygrad, with a mark for PyTorch."""
    left, right, top, parts = 190, 700, 96, []

    def across(speedup):
        return left + (right - left) * math.log2(max(speedup, 1)) / 6

    parts.append(text(20, 30, "How many times faster than plain tinygrad", size=17, weight="600"))
    for i, (label, color) in enumerate(CHIPS.values()):
        parts += [
            box(20 + i * 110, 46, 12, 12, color),
            text(37 + i * 110, 57, label, SOFT),
        ]
    parts += [
        line(248, 45, 248, 59, INK, 2.5),
        text(
            256,
            57,
            "PyTorch on the same chip (at 1x: as slow as plain tinygrad, or slower)",
            SOFT,
        ),
    ]
    y = top
    for title, ending in (
        ("New types and sizes", "-held-out"),
        ("Practice programs", ""),
    ):
        results = {chip: timings(chip, ending) for chip in CHIPS}
        parts.append(text(20, y, title, weight="600"))
        y += 14
        first = y
        for name in results["intel"]:
            parts.append(text(left - 10, y + 17, name, anchor="end"))
            for i, (chip, (_, color)) in enumerate(CHIPS.items()):
                t = results[chip][name]
                ours, torch = t["plain"] / t["ours"], t["plain"] / t["torch"]
                bar = y + 2 + i * 12
                parts.append(box(left, bar, max(across(ours) - left, 1.5), 10, color))
                # The label goes right after the bar, or inside it if PyTorch's mark is in the way.
                end, inside = across(ours), across(ours) - left > 40
                if not end - 3 < across(torch) < end + 36:
                    parts.append(text(end + 6, bar + 9, f"{ours:.1f}x", SOFT, 11))
                elif inside:
                    parts.append(text(end - 6, bar + 9, f"{ours:.1f}x", PAGE, 11, "end"))
                else:
                    parts.append(text(across(torch) + 6, bar + 9, f"{ours:.1f}x", SOFT, 11))
                parts.append(line(across(torch), bar - 1, across(torch), bar + 11, INK, 2.5))
            y += 32
        behind = [line(across(n), first, across(n), y, GRID) for n in (2, 4, 8, 16, 32, 64)]
        parts = parts[:1] + behind + parts[1:]
        parts += [
            text(across(n), y + 14, f"{n}x", SOFT, 11, "middle") for n in (1, 2, 4, 8, 16, 32, 64)
        ]
        y += 46
    save("speed.svg", 760, y - 16, parts)


def rounds():
    """How the compiler grew: speed on top, lines of code below."""
    left, right, top, bottom = 60, 700, 90, 300
    gap = (right - left) / (len(STEPS) - 1)
    parts = [
        text(
            20,
            30,
            "Average speedup over plain tinygrad, version by version",
            size=17,
            weight="600",
        )
    ]
    parts += [line(20, 50, 44, 50, SOFT, 2), text(50, 54, "practice programs", SOFT)]
    parts += [line(180, 50, 204, 50, SOFT, 2, 'stroke-dasharray="4 4"')]
    parts.append(text(210, 54, "new types and sizes", SOFT))

    def up(speedup):
        return bottom - (bottom - top) * (speedup - 1) / 3

    for n in (1, 2, 3, 4):
        parts += [
            line(left, up(n), right, up(n), GRID),
            text(left - 12, up(n) + 4, f"{n}x", SOFT, 11, "end"),
        ]
    first_seven = [n for n in load("intel")["fast"] if n != "causal-1000-tokens"]
    for chip, (label, color) in CHIPS.items():
        for ending, dashes in (("", ""), ("-held-out", 'stroke-dasharray="4 4"')):
            history, points = load(chip + ending)["history"], []
            for i, step in enumerate(STEPS):
                ms = history[step]["ms"]
                names = first_seven if not ending else ms
                points.append(
                    (
                        left + i * gap,
                        up(average(ms[n]["plain"] / ms[n]["ours"] for n in names)),
                    )
                )
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            parts.append(
                f'<polyline points="{path}" fill="none" stroke="{color}" '
                f'stroke-width="2" {dashes}/>'
            )
            parts += [
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>' for x, y in points
            ]
            if not ending:
                parts.append(text(right + 10, points[-1][1] + 4, label))
    parts.append(text(20, 340, "Lines of pass code", weight="600"))
    history = load("intel")["history"]
    for i, (step, (name, what)) in enumerate(STEPS.items()):
        x, tall = left + i * gap, history[step]["lines"] / 12
        parts += [box(x - 14, 440 - tall, 28, tall, "#84b9f3")]
        parts.append(text(x, 434 - tall, str(history[step]["lines"]), SOFT, 11, "middle"))
        parts += [
            text(x, 458, name, size=12, anchor="middle"),
            text(x, 474, what, SOFT, 11, "middle"),
        ]
    save("rounds.svg", 800, 490, parts)


def loop(found, path):
    """One automatic run: the speed after every round, and what was sent back. loop.py draws it."""
    left, right, top, bottom = 60, 700, 100, 320
    names = {"CL": CHIPS["intel"], "CUDA": CHIPS["nvidia"], "NPU": ("Intel NPU", "#7a5ad0")}
    names["CPU"] = ("CPU", "#1a8a7a")
    label, color = names[found["chip"]]
    rounds, start = found["rounds"], found["speed_at_start"] or 1
    speeds, unit = [start] + [r["speed_after"] or start for r in rounds], "x"
    title, lines = f"Average speedup over plain tinygrad after each round, on the {label}", {}
    if (model := found["model"])["model"]:
        speeds = [model["speed"]["read"]] + [r["model_after"]["read"] for r in rounds]
        title, unit = (
            f"Reading a prompt with {model['model']}, after each round, on the {label}",
            "",
        )
        lines = {
            "plain tinygrad, best setting": model["plain_speed"]["read"],
            "plain tinygrad, its default": model["default_speed"]["read"],
        }
    most = max(2, math.ceil(max(speeds) * 1.1))
    if not unit:
        most = math.ceil(most / 100) * 100
    gap = (right - left - 60) / max(1, len(rounds))

    def up(speed):
        return bottom - (bottom - top) * speed / most

    parts = [text(20, 30, title, size=17, weight="600")]
    note = "tokens per second, higher is better. " * (not unit)
    parts.append(text(20, 52, note + "Filled: the round's change was kept", SOFT))
    for n in range(0, most + 1, max(1, most // 4)):
        parts += [line(left, up(n), right, up(n), GRID)]
        parts.append(text(left - 12, up(n) + 4, f"{n}{unit}", SOFT, 11, "end"))
    above = None
    for name, speed in lines.items():
        if above and up(speed) - up(above) < 15:  # no room for a second line and its name
            break
        above = speed
        parts.append(line(left, up(speed), right, up(speed), SOFT, 1.5, 'stroke-dasharray="4 4"'))
        parts.append(text(right, up(speed) - 6, f"{name}: {speed:.0f}", SOFT, 11, "end"))
    dots = [(left + 30 + i * gap, up(s)) for i, s in enumerate(speeds)]
    path_ = " ".join(f"{x:.1f},{y:.1f}" for x, y in dots)
    parts.append(f'<polyline points="{path_}" fill="none" stroke="{color}" stroke-width="2"/>')
    parts.append(text(left, 372, "Sent back:", SOFT, 12))
    for i, (x, y) in enumerate(dots):
        filled = color if not i or rounds[i - 1]["accepted"] else PAGE
        dot = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{filled}"'
        parts.append(f'{dot} stroke="{color}" stroke-width="2"/>')
        parts.append(
            text(x, y - 14, f"{speeds[i]:.2f}x" if unit else f"{speeds[i]:.0f}", INK, 12, "middle")
        )
        parts.append(text(x, 344, f"round {i}" if i else "start", SOFT, 12, "middle"))
        if i:
            back = [t["kind"] for t in rounds[i - 1]["tries"] if not t["accepted"]]
            if not back and not rounds[i - 1]["accepted"]:
                back = [rounds[i - 1]["kind"]]
            parts.append(text(x, 392, "× " * len(back), INK, 15, "middle", "600"))
            for row, kind in enumerate(dict.fromkeys(back)):
                parts.append(text(x, 408 + 14 * row, kind, SOFT, 11, "middle"))
    y = 450
    for i, r in enumerate(rounds, 1):  # what each round tried, in the agent's own words
        said = f"“{html.escape(r['idea'].rstrip('.'))}”" if r["idea"] else "no idea worth trying"
        parts.append(text(20, y, f"Round {i}", SOFT, 12))
        parts.append(text(80, y, f"{said}, {'kept' if r['accepted'] else 'not kept'}", INK, 12))
        y += 20
    if not unit:
        y += 16
        for x, head in ((20, "Tokens per second"), (300, "plain tinygrad"), (450, "our passes")):
            parts.append(text(x, y, head, SOFT, 12, weight="600"))
        end = rounds[-1]["model_after"] if rounds else model["speed"]
        for what, name in (("read", "Reading a prompt"), ("write", "Writing an answer")):
            parts.append(line(20, y + 9, 740, y + 9, GRID))
            y += 28
            parts += [text(20, y, name, INK, 14), text(450, y, f"{end[what]:.0f}", INK, 14)]
            parts.append(text(300, y, f"{model['plain_speed'][what]:.0f}", INK, 14))
    t = found["total"]
    used = f"{t['tokens'] / 10**6:.2f}M" + ("+" if t["tokens_exact"] is False else "")
    done = [x for r in rounds for x in r["tries"]]
    counts = [sum(x["checks"]["count"].values()) for x in done if x.get("checks")]
    numbers = [
        (t["rounds"], "rounds"),
        (f"{t['tries_accepted']} of {t['tries']}", "hand-ins kept"),
        (sum(x["kind"] == "wrong answers" for x in done), "wrong answers caught"),
        (used, "tokens, as reported"),
    ]
    if counts:
        numbers.insert(2, (f"up to {max(counts)}", "checks per hand-in"))
    y += 52
    for i, (number, what) in enumerate(numbers):
        parts.append(text(20 + 148 * i, y, str(number), INK, 22, weight="600"))
        parts.append(text(20 + 148 * i, y + 20, what, SOFT, 12))
    logs = [r["used"].get("transcript") for r in rounds]
    if logs and all(logs):  # a second count, from the agents' own logs
        new = sum(x["tokens"] for x in logs) / 10**6
        parts.append(text(20 + 148 * i, y + 36, f"{new:.2f}M new in logs", SOFT, 12))
    save(path, 760, y + 56, parts)


def qwen():
    """The rounds on Qwen, with every version timed again later in five fresh starts."""
    found, name = load("qwen"), "nvidia-qwen3.5-0.8b"
    history = load(name)["history"]

    def speed(version):
        """Tokens per second. For writing, the chunk size makes no difference, so all runs count."""
        sizes = [r for r in history[version].values() if isinstance(r, list)]
        read = min(statistics.median(x["read"] for x in r) for r in sizes)
        write = statistics.median(x["write"] for r in sizes for x in r)
        return dict(read=1024e3 / read, write=32e3 / write)

    model, now = found["model"], speed("before")
    model["plain_speed"], model["speed"] = speed("plain"), now
    for r in found["rounds"]:
        now = speed(f"9-qwen-{r['round']}") if r["accepted"] else now
        r["model_after"] = now
        print(r["round"], {k: round(v, 1) for k, v in now.items()})
    loop(found, RESULTS / "qwen.svg")


def model():
    """The picture of a whole model, in plain tinygrad and with the final passes."""
    runs = load("qwen-repaired")["runs"]

    def middle(way, what):
        if what == "read":
            return 1e6 / statistics.median(x["lengths"]["1000"] for x in runs[way])
        return 32e3 / statistics.median(x["write"] for x in runs[way])

    pairs = [
        (title, middle("plain", what), middle("repaired", what))
        for what, title in (("read", "Reading 1,000 tokens"), ("write", "Writing"))
    ]

    def draw(c):
        parts = [picture.title(c, "Qwen3.5-0.8B on a laptop GPU, tokens per second")]
        for top, (title, plain, ours) in zip((66, 176), pairs, strict=True):
            parts.append(picture.text(c, picture.SIDE, top, title, bold=True))
            rows = (("Plain tinygrad", plain, c.other, ""), ("With our passes", ours, c.ours, "x"))
            for at, (name, value, color, more) in enumerate(rows):
                y, wide = top + 12 + 32 * at, 310 * value / ours
                more = f" ({ours / plain:.1f}x)" if more else ""
                parts.append(picture.text(c, picture.SIDE, y + 16, name, color=c.soft))
                parts.append(picture.bar(c, 150, y, wide, color=color))
                parts.append(picture.text(c, 158 + wide, y + 16, f"{value:,.0f}{more}", bold=True))
        small = "Each pair of bars has its own scale."
        return [*parts, picture.text(c, picture.SIDE, 280, small, picture.SMALL, c.soft)]

    says = ". ".join(
        f"{title}: {plain:,.0f} tokens per second in plain tinygrad, {ours:,.0f} with our passes"
        for title, plain, ours in pairs
    )
    picture.save(RESULTS / "model", 294, draw, says)


def best():
    """The README's picture: every PyTorch and JAX program that a pass changes, as a dot."""
    torch, jax = load("pytorch-autotune")["starts"], load("jax")["starts"]
    tuned = "against max-autotune"
    masks = "against its fast kernels, by hand"
    groups = [
        ("PyTorch, sigmoid", f"{tuned} or by hand", torch, "fuse_sigmoid"),
        ("PyTorch, vision", tuned, torch, "trim_attention"),
        ("PyTorch, masks", masks, torch, "skip_hidden"),
        ("JAX, NVIDIA GPU", "against cuDNN by hand *", jax["CUDA"], ""),
        ("JAX, CPU", "against jax.jit", jax["CPU"], ""),
    ]
    rows = []
    for name, rival, starts, part in groups:
        speeds = []
        for program, first in starts[0].items():
            if any(part in fired for fired in first["passes"]):
                ways = set.intersection(*(set(s[program]) for s in starts))
                ways = [w for w in ways if w not in ("passes", "compile seconds")]
                speeds.append(
                    min(
                        statistics.median(s[program][w] / s[program]["ours"] for s in starts)
                        for w in ways
                        if not w.startswith("ours")
                    )
                )
        rows.append((name, rival, sorted(speeds)))
        print(f"{name:18} {len(speeds):2} programs, {min(speeds):.2f}x to {max(speeds):.2f}x")
    top, row, low, high = 84, 50, math.log(0.5), math.log(5)
    height = top + row * len(rows) + 52

    def draw(c):
        def x(value):
            return 250 + (math.log(value) - low) / (high - low) * (picture.WIDTH - 250 - 30)

        end = top + row * len(rows)
        parts = [picture.title(c, "Times as fast as the fastest way we timed")]
        for value in (0.5, 1, 2, 4):
            color = c.ink if value == 1 else c.line
            parts.append(picture.line(c, x(value), top - 12, x(value), end, color, 1.5))
            says = (f"{value:g}x", picture.SMALL, c.soft, "middle")
            parts.append(picture.text(c, x(value), end + 18, *says))
        parts.append(picture.text(c, x(1) - 10, 62, "slower", picture.SMALL, c.soft, "end"))
        parts.append(picture.text(c, x(1) + 10, 62, "faster", picture.SMALL, c.soft))
        for i, (name, rival, speeds) in enumerate(rows):
            y = top + row * i
            parts.append(picture.text(c, picture.SIDE, y + 12, name))
            parts.append(picture.text(c, picture.SIDE, y + 30, rival, picture.SMALL, c.soft))
            parts += [picture.dot(c, x(v), y + 10, size=6) for v in speeds]
        note = "* One of the 11 programs has no version by hand, so it is against jax.jit."
        parts.append(picture.text(c, picture.SIDE, end + 42, note, picture.SMALL, c.soft))
        return parts

    ranges = "; ".join(f"{n}, {r}: {s[0]:.2f}x to {s[-1]:.2f}x" for n, r, s in rows)
    says = f"Times as fast as the fastest way we timed. {ranges}"
    picture.save(RESULTS / "best", height, draw, says)


def idea(name, chip, program, before, after, draw, notes):
    """One idea an agent had: the work before and after it, and the time each took."""
    history = load(chip)["history"]
    times = [history[version]["ms"][program]["ours"] for version in (before, after)]

    def both(c):
        parts = []
        for side, (title, note, ms) in enumerate(
            zip(("Before", "After"), notes, times, strict=True)
        ):
            x, wide = picture.SIDE + side * 300, 190 * ms / max(times)
            tables = "\n".join(draw(x, 46, side))
            for light, dark in DARK.items() if c is picture.DARK else ():
                tables = tables.replace(light, dark)
            digits = 0 if ms >= 10 else 1 if ms >= 3 else 2
            parts += [
                picture.text(c, x, 30, title, bold=True),
                tables,
                picture.text(c, x, 224, note, picture.SMALL, c.soft),
                picture.bar(c, x, 236, wide, color=c.ours if side else c.other),
                picture.text(c, x + wide + 8, 252, f"{ms:.{digits}f} ms", bold=True),
            ]
        return parts

    says = f"Before: {notes[0]}, {times[0]:.3g} ms. After: {notes[1]}, {times[1]:.3g} ms"
    picture.save(RESULTS / name, 270, both, says)
    print(f"{name}: {program} on {chip}, {times[0]:.2f} to {times[1]:.2f} ms")


def cells(x, y, rows, columns, color, size=13):
    """A table of numbers. `color(row, column)` says how each one is filled."""
    return [
        box(x + c * size, y + r * size, size - 1.5, size - 1.5, color(r, c))
        for r in range(rows)
        for c in range(columns)
    ]


def frame(x, y, size):
    where = f'x="{x - 0.75:.2f}" y="{y - 0.75:.2f}" width="{size}" height="{size}"'
    return f'<rect {where} fill="none" stroke="{INK}" stroke-width="1.5"/>'


def ideas():
    """Pictures of four ideas from agents. Tables are much smaller than real ones."""
    work, faint = "#8b7fd6", FAINT
    lanes = ("#257de0", "#f47230", "#2a9d6f", "#8b7fd6")

    def side_by_side(x, y, after):
        def color(r, c):
            return (
                (lanes[c] if r == 0 and c < 4 else faint)
                if after
                else (lanes[r] if r < 4 and c == 0 else faint)
            )

        return cells(x, y, 12, 20, color)

    def one_kernel(x, y, after):
        if not after:
            return cells(x, y, 12, 12, lambda r, c: work)
        here = cells(x, y, 12, 12, lambda r, c: work if 4 <= r < 8 and 4 <= c < 8 else faint)
        return [*here, frame(x + 52, y + 52, 52)]

    def skip_masked(x, y, after):
        def needed(r, c):
            return 0 <= r - c < 3

        def color(r, c):
            block = [(r // 2 * 2 + i, c // 2 * 2 + j) for i in (0, 1) for j in (0, 1)]
            if needed(r, c):
                return work
            return LIGHT if not after or any(needed(*b) for b in block) else faint

        return cells(x, y, 12, 12, color)

    def even_sizes(x, y, after):
        if not after:
            return cells(x, y, 10, 10, lambda r, c: work)
        parts = cells(x, y, 12, 12, lambda r, c: work if r < 10 and c < 10 else LIGHT)
        return parts + [frame(x + r * 52, y + c * 52, 52) for r in range(3) for c in range(3)]

    idea(
        "idea-neighbours",
        "intel",
        "normal-small-heads",
        "1-by-hand",
        "2-first-agents",
        side_by_side,
        (
            "Each lane (a color) reads its own row",
            "Lanes share a row, so one read is enough",
        ),
    )
    idea(
        "idea-one-kernel",
        "nvidia",
        "causal",
        "3-merged",
        "4-round-1",
        one_kernel,
        (
            "All scores go to slow memory and back",
            "One block at a time, used right away",
        ),
    )
    idea(
        "idea-skip-masked",
        "intel",
        "sliding-window",
        "4-round-1",
        "5-round-2",
        skip_masked,
        (
            "Masked scores (light) are computed too",
            "Fully masked blocks (gray) are skipped",
        ),
    )
    idea(
        "idea-even-sizes",
        "nvidia",
        "causal-1000-tokens",
        "6-round-3",
        "7-round-4",
        even_sizes,
        (
            "Doesn't fit into blocks: slow loops",
            "Padding (light) makes it fit: fast blocks",
        ),
    )


def averages(chip, ending, way, group=slice(None)):
    """Average speedup over `way`: the median over starts, then the lowest and highest start."""
    practice = not ending
    names = [n for n in timings(chip, ending) if not (practice and n == "causal-1000-tokens")]
    runs = [timings(chip, ending)] + [run["fast"] for run in load("repeat" + ending)[chip]]
    middle, *starts = [average(t[n][way] / t[n]["ours"] for n in names[group]) for t in runs]
    return f"{middle:.2f}x ({min(starts):.2f} to {max(starts):.2f})"


def headline():
    """The README's first table."""
    places = [(chip, ending) for chip in CHIPS for ending in ("", "-held-out")]
    columns = [f"{chip}, {what}" for chip, _ in CHIPS.values() for what in ("practice", "new")]
    print("| Average speedup | " + " | ".join(columns) + " |")
    print("|---|---|---|---|---|")
    for title, step in (("Before the agents", "1-by-hand"), ("After", "7-round-4")):
        cells = []
        for chip, ending in places:
            ms = load(chip + ending)["history"][step]["ms"]
            names = [n for n in ms if n != "causal-1000-tokens"]
            cells.append(f"{average(ms[n]['plain'] / ms[n]['ours'] for n in names):.2f}x")
        print(f"| {title} \\* | {' | '.join(cells)} |")
    for title, way in (
        ("**After, ten starts**", "plain"),
        ("Against PyTorch, ten starts", "torch"),
    ):
        print(f"| {title} | {' | '.join(averages(*place, way) for place in places)} |")


def groups():
    """Averages by group, in docs/EVALUATION.md."""
    print("\n| Ten starts | Intel GPU, vs plain | vs PyTorch | NVIDIA GPU, vs plain | vs PyTorch |")
    print("|---|---|---|---|---|")
    for title, ending, group in (
        ("Four new attention types", "-held-out", slice(4)),
        ("Five new sizes of known types", "-held-out", slice(4, None)),
        ("All nine new programs", "-held-out", slice(None)),
        ("Practice programs", "", slice(None)),
    ):
        cells = [averages(c, ending, way, group) for c in CHIPS for way in ("plain", "torch")]
        print(f"| {title} | {' | '.join(cells)} |")


def tables():
    """The numbers behind the charts, as Markdown."""
    for ending, title in (
        ("-held-out", "New types and sizes"),
        ("", "Practice programs"),
    ):
        print(f"\n**{title}** (ms: plain tinygrad / ours / PyTorch)\n")
        print(
            "| Program | Intel GPU | vs plain | vs PyTorch | NVIDIA GPU | vs plain | vs PyTorch |"
        )
        print("|---|---|---|---|---|---|---|")
        results = {chip: timings(chip, ending) for chip in CHIPS}
        for name in results["intel"]:
            row = f"| {name} |"
            for chip in CHIPS:
                t = results[chip][name]
                digits = 1 if chip == "intel" and t["ours"] > 3 else 2
                times = " / ".join(f"{t[w]:.{digits}f}" for w in WAYS)
                row += f" {times} | {t['plain'] / t['ours']:.2f}x | {t['torch'] / t['ours']:.2f}x |"
            print(row)
        row = "| **average** |"
        for chip in CHIPS:
            t = [v for n, v in results[chip].items() if n != "causal-1000-tokens"]
            plain, torch = (average(x[w] / x["ours"] for x in t) for w in ("plain", "torch"))
            row += f" | **{plain:.2f}x** | **{torch:.2f}x** |"
        print(row)


if __name__ == "__main__":
    speed()
    rounds()
    ideas()
    qwen()
    model()
    best()
    headline()
    groups()
    tables()
