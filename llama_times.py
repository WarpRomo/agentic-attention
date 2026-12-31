"""Time llama.cpp on the same work as models.py: read a prompt, then write an answer after 1,024.

It runs llama.cpp's own llama-bench. That waits for the GPU before it stops the clock, and asks for
the scores of the last token only when it reads, as we do. Loading and warming up don't count. When
it writes, it doesn't pick the likeliest token but takes a random one, which saves it a little work.
Every layer is on the GPU. Weights stay as they are in the file.
"""

import json
import os
import statistics
import subprocess
from pathlib import Path

import models

# Its own defaults (at most 512 tokens at once), then more at once, and without flash attention.
SETTINGS = {
    "llama.cpp": ["-ub", "512", "-fa", "on"],
    "llama.cpp, 2,048 at once": ["-ub", "2048", "-fa", "on"],
    "llama.cpp, no flash attention": ["-ub", "512", "-fa", "off"],
}


def bench(folder, weights, more):
    """llama-bench's results, one per test."""
    command = [Path(folder) / "llama-bench", "-m", weights, "-ngl", "99", "-r", "5", "-o", "json"]
    libraries = f"{folder}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    env = os.environ | {"LD_LIBRARY_PATH": libraries}
    done = subprocess.run(
        [*map(str, command), *more], capture_output=True, text=True, env=env, timeout=900
    )
    if done.returncode:
        raise SystemExit(f"llama-bench failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout)


def one_start(folder, weights, settings, lengths):
    """Median ms in one fresh start, in the same form as models.one_size."""
    sizes = ",".join(map(str, [*lengths, models.PROMPT]))
    read = bench(folder, weights, [*settings, "-p", sizes, "-n", "0"])
    write = bench(
        folder, weights, [*settings, "-p", "0", "-n", str(models.ANSWER), "-d", str(models.PROMPT)]
    )
    ms = {t["n_prompt"]: statistics.median(t["samples_ns"]) / 1e6 for t in read}
    about = {k: read[0].get(k) for k in ("build_commit", "build_number", "model_type", "n_ubatch")}
    return dict(
        lengths={n: ms[n] for n in lengths},
        read=ms[models.PROMPT],
        write=statistics.median(write[0]["samples_ns"]) / 1e6,
        about=about | {"settings": " ".join(settings)},
    )
