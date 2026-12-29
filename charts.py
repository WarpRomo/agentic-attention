"""Draw the README's charts and tables from the files in results/. Needs nothing but Python.

python charts.py
"""

import json
import math
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
INK, SOFT, GRID, PAGE = "#191919", "#666666", "#e7e7e7", "#ffffff"
CHIPS = {"intel": ("Intel", "#257de0"), "nvidia": ("NVIDIA", "#f47230")}
WAYS = ("plain", "ours", "torch")
STEPS = {
    "1-by-hand": ("by hand", ""),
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
    parts = [head, f'<rect width="{width}" height="{height}" fill="{PAGE}"/>', *parts, "</svg>"]
    (RESULTS / name).write_text("\n".join(parts) + "\n", encoding="utf-8", newline="\n")


def speed():
    """Every program: how much faster than plain tinygrad, with a mark for PyTorch."""
    left, right, top, parts = 190, 700, 96, []

    def across(speedup):
        return left + (right - left) * math.log2(max(speedup, 1)) / 6

    parts.append(text(20, 30, "How many times faster than plain tinygrad", size=17, weight="600"))
    for i, (label, color) in enumerate(CHIPS.values()):
        parts += [box(20 + i * 80, 46, 12, 12, color), text(37 + i * 80, 57, label, SOFT)]
    parts += [
        line(186, 45, 186, 59, INK, 2.5),
        text(
            194, 57, "PyTorch on the same chip (at 1x: as slow as plain tinygrad, or slower)", SOFT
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
            20, 30, "Average speedup over plain tinygrad, version by version", size=17, weight="600"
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
                    (left + i * gap, up(average(ms[n]["plain"] / ms[n]["ours"] for n in names)))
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
    save("rounds.svg", 770, 490, parts)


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
    print("| Average speedup | Intel, practice | Intel, new | NVIDIA, practice | NVIDIA, new |")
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
    print("\n| Ten starts | Intel, vs plain | vs PyTorch | NVIDIA, vs plain | vs PyTorch |")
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
        print("| Program | Intel | vs plain | vs PyTorch | NVIDIA | vs plain | vs PyTorch |")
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
    headline()
    groups()
    tables()
