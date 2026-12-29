# The evaluation in full

Back to the [README](../README.md). The passes are explained in [PASSES.md](PASSES.md).

## Every number

<!-- python charts.py prints these tables -->
**New types and sizes** (ms: plain tinygrad / ours / PyTorch)

| Program | Intel | vs plain | vs PyTorch | NVIDIA | vs plain | vs PyTorch |
|---|---|---|---|---|---|---|
| cosine | 38.8 / 18.1 / 21.2 | 2.14x | 1.17x | 2.20 / 1.02 / 0.85 | 2.15x | 0.83x |
| cross | 18.5 / 9.3 / 11.9 | 1.98x | 1.27x | 1.03 / 0.66 / 0.92 | 1.57x | 1.40x |
| alibi | 23.0 / 10.9 / 19.3 | 2.11x | 1.77x | 2.11 / 0.61 / 1.06 | 3.48x | 1.74x |
| sigmoid | 28.4 / 14.0 / 19.7 | 2.03x | 1.41x | 1.40 / 0.96 / 2.09 | 1.46x | 2.19x |
| normal-long | 93.2 / 22.2 / 28.5 | 4.19x | 1.28x | 4.67 / 0.99 / 0.68 | 4.71x | 0.69x |
| normal-odd-size | 32.4 / 13.3 / 14.7 | 2.43x | 1.10x | 2.05 / 0.70 / 0.44 | 2.95x | 0.64x |
| causal-short | 39.5 / 5.6 / 6.2 | 7.04x | 1.10x | 1.07 / 0.58 / 0.26 | 1.86x | 0.45x |
| linear-small-heads | 5.6 / 3.6 / 3.6 | 1.55x | 1.01x | 0.81 / 0.71 / 0.47 | 1.14x | 0.66x |
| gated-deltanet-token-big | 1.27 / 1.29 / 2.98 | 0.98x | 2.31x | 0.26 / 0.26 / 0.16 | 0.99x | 0.63x |
| **average** | | **2.33x** | **1.33x** | | **1.99x** | **0.89x** |

**Practice programs** (ms: plain tinygrad / ours / PyTorch)

| Program | Intel | vs plain | vs PyTorch | NVIDIA | vs plain | vs PyTorch |
|---|---|---|---|---|---|---|
| normal | 37.6 / 17.2 / 16.0 | 2.18x | 0.93x | 2.11 / 0.84 / 0.66 | 2.51x | 0.78x |
| normal-small-heads | 126.5 / 20.8 / 26.2 | 6.08x | 1.26x | 3.55 / 0.88 / 0.62 | 4.04x | 0.71x |
| causal | 75.6 / 10.7 / 10.8 | 7.05x | 1.01x | 2.44 / 0.90 / 0.42 | 2.71x | 0.47x |
| sliding-window | 158.0 / 7.3 / 37.5 | 21.68x | 5.15x | 4.49 / 0.92 / 1.35 | 4.88x | 1.46x |
| grouped-query | 40.8 / 19.3 / 16.4 | 2.12x | 0.85x | 9.72 / 0.85 / 0.67 | 11.40x | 0.79x |
| linear | 7.3 / 4.8 / 2.7 | 1.51x | 0.56x | 0.67 / 0.45 / 0.83 | 1.49x | 1.87x |
| gated-deltanet-token | 1.27 / 1.27 / 2.78 | 1.00x | 2.19x | 0.23 / 0.23 / 0.16 | 0.98x | 0.68x |
| causal-1000-tokens | 182.3 / 12.7 / 10.7 | 14.35x | 0.85x | 26.19 / 1.09 / 0.43 | 23.96x | 0.40x |
| **average** | | **3.50x** | **1.30x** | | **3.01x** | **0.87x** |

"vs" columns say how many times faster ours is, so below 1x means slower. The average leaves out `causal-1000-tokens`,
which was added late. PyTorch gets the faster of its built-in attention and the same formula written out. Both tables
are medians of three repeat runs ([practice](../results/repeat.json), [new](../results/repeat-held-out.json)).

**Where ours is slower**
- **NVIDIA, against PyTorch:** most softmax attention, worst for causal (0.47x, and 0.40x at 1,000 tokens). PyTorch
  gets faster with a causal mask (0.66 to 0.42 ms) and ours doesn't (0.84 to 0.90), because it still computes the
  hidden half. One token of Gated DeltaNet is slower too (0.68x), and no pass helps it. On the new programs the worst is short causal attention (0.45x).
- **Intel, linear attention against PyTorch (0.56x):** 60% of our time is one matrix multiply that no pass touches.
- **Intel, 1,008 tokens:** 28 ms, against 11 for 1,024. [Sizes](../results/sizes.json)
- **Averages hide a lot.** On Intel, sliding window (5.2x) and one token of Gated DeltaNet (2.2x) make up the lead
  over PyTorch on practice programs. PyTorch's built-in attention is slow there with any mask you pass in: 63 ms,
  against 26 without one (timed separately). So sliding window is compared with the written-out version, 38 ms.

**Against tinygrad's own search (BEAM, width 2, one run each).** Ours was faster on 15 of 16. BEAM won on the Gated
DeltaNet token on Intel (0.99 ms against 1.38). It searched for 2 to 5 minutes per program on Intel and 12 to 68
seconds on NVIDIA. A wider search might do better.

**A whole model.** [This example](../examples/gpt2_size.py) has the sizes of GPT-2 small with random weights. It reads
a prompt and scores the next token:

| | Plain | Ours | Speedup |
|---|---|---|---|
| Intel, 1,024 tokens | 620 ms | 201 ms | 3.08x |
| Intel, 1,000 tokens | 651 ms | 221 ms | 2.94x |
| NVIDIA, 1,024 tokens | 20.9 ms | 17.2 ms | 1.22x |
| NVIDIA, 1,000 tokens | 101.1 ms | 80.6 ms | 1.25x |

NVIDIA gains little because attention is a small part of the time there. Most goes to the model's other matrix
multiplies, which the passes barely change.

## Over time

![Speed and lines per version](../results/rounds.svg)

- **By hand:** two passes to get started, written with Claude Code but outside the loop.
- **First agents:** ten short agent runs. Two of their passes were kept right away.
- **Merged:** the best ideas from all ten, combined into general passes. This too was done outside the loop.
- **Rounds 1 to 4:** one agent per round, through the agent loop. NVIDIA's jump in round 1 is `one_kernel`. After
  round 3 was accepted, two problems its checks had missed were fixed: a crash with partly changed masks, found by the
  tests, and a slowdown with masks read from memory, found by the agent.

The chart uses the first run, before the timings were repeated. It levels off. On new programs, rounds 3 and 4 added nothing on average. Round 4 fixed awkward sizes, which the
averages don't include: causal attention with 1,000 tokens became 14x faster than plain tinygrad on Intel and 24x on
NVIDIA.

## How much should agents get to hear?

Before the long run, six agents got the same task on Intel:

| Setup | Speedup on practice programs, two runs | Lines | Tokens |
|---|---|---|---|
| One try, no feedback | 1.39x, 1.40x | 220, 219 | 165k, 156k |
| Three tries, told why it failed | 1.40x, 1.40x | 204, 168 | 144k, 167k |
| The same, plus earlier lessons | 1.76x, 1.73x | 203, 195 | 114k, 113k |

Lessons helped most, though two runs each is little evidence. Two hand-ins were sent back, for programs at 0.95x and
0.96x. That is close to timing noise: timed again, the second came out at 0.99x and 1.01x. The original decisions
stand here, and since then the compiler times close calls twice. [All runs](../results/setups.json)

## How it was tested

- **Right answers.** Compared with a 32-bit answer. The error may be at most 1.5 times plain tinygrad's, plus a small
  margin. The tests add small, odd and extreme sizes, and inputs with huge numbers, infinities and NaNs. All 108
  checks per chip passed on practice programs, and all 102 on the new ones. This is testing, not proof.
- **Known difference.** Where plain tinygrad overflows 16 bits or rounds a tiny weight to 0, ours sometimes gives a
  number or infinity where plain gives NaN.
- **New programs.** [held_out.py](../held_out.py) has four new attention types and five new sizes. The first ten
  agents could have opened it, because it was in the repo they worked from. Their transcripts show that none did. It
  was moved out before the setup runs and the four rounds. It first ran after the passes were final, and nothing was
  changed because of it. Only its timings were repeated later. Whoever merged the passes (the main Claude Code
  session) did know what was in it. Grouped-query attention was held out at first, but an agent thought of it by
  itself, so it moved to practice before any held-out run, and two new types were added.
- **Hints.** Each round's agent got a note on where to look. For round 1 it said that small attention kernels avoid
  storing the scores, which is Flash Attention's idea. Round 3 was asked to trim.
- **Timing.** The median of three sets of buffers, with versions taking turns. It turned out late that whichever
  version ran right after plain tinygrad looked up to 10% slower on NVIDIA. That inflated the gains agents saw in
  rounds 1, 3 and 4. All results on this page except the setup table were timed again after the fix. The README's handoff example wasn't.
- **Repeat runs.** Everything in the two big tables was timed again at the end, three times per chip, with tinygrad's
  default settings and the same passes. The first run is kept in [results](../results/). The averages moved like this:

| First run, then repeats | Intel, vs plain | vs PyTorch | NVIDIA, vs plain | vs PyTorch |
|---|---|---|---|---|
| Four new attention types | 2.01x, 2.07x | 1.28x, 1.39x | 2.16x, 2.03x | 1.53x, 1.45x |
| Five new sizes of known types | 2.51x, 2.56x | 1.23x, 1.29x | 2.01x, 1.96x | 0.69x, 0.61x |
| All nine new programs | 2.27x, 2.33x | 1.25x, 1.33x | 2.08x, 1.99x | 0.98x, 0.89x |
| Practice programs | 3.47x, 3.50x | 1.31x, 1.30x | 3.15x, 3.01x | 0.91x, 0.87x |

- **Why NVIDIA dropped.** Plain tinygrad lands on one of two speeds each time it starts there, up to 15% apart on some
  programs, and the first run had caught the slow one on three of them (cosine, normal and normal with small heads).
  On the new programs ours was also 3% to 9% slower than in the first run, for reasons not looked into, and PyTorch
  was a third faster on the Gated DeltaNet token. The pass tables, the chart over time, BEAM and the whole model still
  come from single runs, so their NVIDIA numbers can be off by about as much.
- **Machine.** Core Ultra 7 255HX (its built-in GPU, driver 26.44.40734.8) and RTX 5060 Laptop (driver 617.71), in
  WSL2. tinygrad 0.15.0, PyTorch 2.16.0. The settings and commands are in each file in [results](../results/).
- **A bug a fresh install found.** tinygrad saves work on disk without knowing which passes were on, so plain and
  improved kernels could get mixed up. The compiler now turns that cache off, and a test covers it. The repeat runs
  used default settings, and everything else was measured with it off.
- **Tokens.** 859k for the six setup runs and 775k for the four rounds. The first ten agents weren't counted.

To repeat it (`--torch` is a Python that has PyTorch, and `--held-out` runs the new programs):

```
python evaluate.py --chip nvidia --torch path/to/python
python evaluate.py --chip nvidia --torch path/to/python --held-out
python charts.py
```

**Limits.** Two laptop GPUs, attention only, 16-bit numbers for most of the gains, one model as the agent.
