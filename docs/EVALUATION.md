# The evaluation in full

Back to the [README](../README.md). The passes are explained in [PASSES.md](PASSES.md).

## Every number

<!-- python charts.py prints these tables -->
**New types and sizes** (ms: plain tinygrad / ours / PyTorch)

| Program | Intel | vs plain | vs PyTorch | NVIDIA | vs plain | vs PyTorch |
|---|---|---|---|---|---|---|
| cosine | 38.4 / 17.8 / 19.5 | 2.15x | 1.09x | 2.20 / 1.01 / 0.88 | 2.18x | 0.87x |
| cross | 18.7 / 9.4 / 11.1 | 1.99x | 1.18x | 1.01 / 0.63 / 0.95 | 1.60x | 1.51x |
| alibi | 23.1 / 11.0 / 19.1 | 2.10x | 1.74x | 2.12 / 0.59 / 1.06 | 3.59x | 1.80x |
| sigmoid | 28.2 / 13.4 / 18.7 | 2.10x | 1.39x | 1.40 / 0.94 / 2.09 | 1.48x | 2.21x |
| normal-long | 93.2 / 22.3 / 28.4 | 4.19x | 1.28x | 4.69 / 0.99 / 0.68 | 4.73x | 0.69x |
| normal-odd-size | 32.6 / 13.2 / 14.4 | 2.47x | 1.09x | 2.05 / 0.69 / 0.45 | 2.97x | 0.65x |
| causal-short | 39.6 / 5.7 / 6.2 | 6.93x | 1.08x | 1.05 / 0.55 / 0.26 | 1.91x | 0.47x |
| linear-small-heads | 5.6 / 3.6 / 3.6 | 1.55x | 1.00x | 0.79 / 0.70 / 0.47 | 1.14x | 0.68x |
| gated-deltanet-token-big | 1.29 / 1.30 / 2.86 | 0.99x | 2.20x | 0.24 / 0.24 / 0.16 | 0.99x | 0.68x |
| **average** | | **2.34x** | **1.30x** | | **2.02x** | **0.93x** |

**Practice programs** (ms: plain tinygrad / ours / PyTorch)

| Program | Intel | vs plain | vs PyTorch | NVIDIA | vs plain | vs PyTorch |
|---|---|---|---|---|---|---|
| normal | 37.2 / 16.8 / 16.2 | 2.22x | 0.96x | 2.11 / 0.86 / 0.64 | 2.47x | 0.75x |
| normal-small-heads | 126.4 / 20.5 / 26.2 | 6.16x | 1.28x | 3.55 / 0.89 / 0.60 | 3.99x | 0.67x |
| causal | 75.6 / 10.7 / 10.8 | 7.08x | 1.01x | 2.44 / 0.91 / 0.42 | 2.69x | 0.47x |
| sliding-window | 157.6 / 7.1 / 38.3 | 22.30x | 5.41x | 4.49 / 0.93 / 1.35 | 4.83x | 1.45x |
| grouped-query | 40.9 / 19.4 / 16.5 | 2.11x | 0.85x | 9.87 / 0.88 / 0.67 | 11.28x | 0.77x |
| linear | 7.2 / 4.8 / 2.7 | 1.51x | 0.56x | 0.67 / 0.45 / 0.83 | 1.48x | 1.83x |
| gated-deltanet-token | 1.31 / 1.30 / 2.85 | 1.01x | 2.19x | 0.23 / 0.23 / 0.17 | 0.99x | 0.73x |
| causal-1000-tokens | 182.4 / 12.6 / 10.8 | 14.45x | 0.86x | 26.73 / 1.11 / 0.44 | 23.98x | 0.39x |
| **average** | | **3.54x** | **1.32x** | | **2.99x** | **0.86x** |

"vs" columns say how many times faster ours is, so below 1x means slower. The average leaves out `causal-1000-tokens`,
which was added late. PyTorch gets the faster of its built-in attention and the same formula written out. Both tables
are medians of ten fresh starts ([practice](../results/repeat.json), [new](../results/repeat-held-out.json)).

**Where ours is slower**
- **NVIDIA, against PyTorch:** most softmax attention, worst for causal (0.47x, and 0.39x at 1,000 tokens). PyTorch
  gets faster with a causal mask (0.64 to 0.42 ms) and ours doesn't (0.86 to 0.91), because it still computes the
  hidden half. One token of Gated DeltaNet is slower too (0.73x), and no pass helps it. On the new programs the worst
  is short causal attention (0.47x).
- **Intel, linear attention against PyTorch (0.56x):** 60% of our time is one matrix multiply that no pass touches.
- **Intel, 1,008 tokens:** 28 ms, against 11 for 1,024. [Sizes](../results/sizes.json)
- **Averages hide a lot.** On Intel, sliding window (5.4x) and one token of Gated DeltaNet (2.2x) make up the lead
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

The chart uses the first run, before the ten starts. It levels off. On new programs, rounds 3 and 4 added nothing on
average. Round 4 fixed awkward sizes, which the averages don't include: causal attention with 1,000 tokens became 14x
faster than plain tinygrad on Intel and 24x on NVIDIA.

Every idea the agents had, kept or not, with what they learned from it, is in [IDEAS.md](IDEAS.md).

## Example: one round

Round 1 of the long run, from [its log](../results/long-run.json):

1. **Compiler to agent.** `causal` on NVIDIA takes 1.61 ms in five steps. The slowest is the last matrix multiply.
2. **Agent to compiler.** A new pass that does all of softmax attention in one kernel, so the scores never go through
   memory.
3. **Compiler: no.** "Not enough gain: 1.008x on average, and it needs 1.03x."
4. **The agent looks into it.** The pass never ran. tinygrad had kept an old copy of the function the pass plugs into,
   which was a bug in `compiler.py`. The agent worked around it and handed in again.
5. **Compiler: yes.** 1.63x on average, with 237 more lines. (A timing flaw found later made this up to 10% too high.)

The compiler decides, not the agent. A change must give right answers everywhere, make the practice programs 1.03x
faster or save 10 lines, and make no program slower than 0.97x. That last rule also costs speed: one hand-in was 1.60x
faster on average but was sent back because one program came out at 0.95x. The version accepted instead was 1.40x.

The passes now include four rules about loops and memory reads, and three that recognise attention. `one_kernel`, the
one from this handoff, is a whole kernel design in the style of [Flash Attention](https://arxiv.org/abs/2205.14135).
[All passes, with code before and after](PASSES.md)

## Comparing agent setups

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

- **Right answers.** [checks.py](../checks.py) compares every answer with plain tinygrad's and with the exact one,
  worked out in 32 bits. Each value has to be the same kind (a number, NaN, infinity or minus infinity) as one of the
  two. The error may be at most 1.5 times plain tinygrad's plus a small margin, both at worst and typically. The checks
  cover odd sizes, masks from a formula or from memory, writing the answer over an input, huge numbers, infinities,
  NaNs, and random programs. All 388 checks per chip passed with the practice programs, and all 378 with the new ones,
  each with 200 random programs. This is testing, not proof.
- **Where ours differs from plain tinygrad.** When 16 bits overflow, or round a tiny weight to 0, plain tinygrad can
  give NaN where ours gives a number or infinity. In every case we found, ours matched the 32-bit answer.
- **Do the checks catch bugs?** We put 14 bugs into the passes on purpose, one at a time. At first 5 got through, so
  the checks were extended, and now all 14 are caught. The version from round 3 that crashed is caught too.
- **Bugs the checks found.** These checks are newer than the four rounds. They found two crashes in the final passes:
  `one_kernel` on a mask that was changed after it was saved in memory, and `skip_masked` when the mask hides the whole
  first block. Both were fixed outside the loop. The GPU code of all 17 timed programs stayed the same, so nothing had
  to be timed again.
- **New programs.** [held_out.py](../held_out.py) has four new attention types and five new sizes. The first ten
  agents could have opened it, because it was in the repo they worked from. Their transcripts show that none did. It
  was moved out before the setup runs and the four rounds. It first ran after the passes were final, and nothing was
  changed because of it. Only its timings were repeated later, as below. The main Claude Code session, which merged
  the passes, also chose these programs, so it did know what was in there. Grouped-query attention was held out at
  first, but an agent thought of it by itself, so it moved to practice before any held-out run, and two new types were
  added.
- **Hints.** Each round's agent got a note on where to look. For round 1 it said that small attention kernels avoid
  storing the scores, which is Flash Attention's idea. Round 3 was asked to trim.
- **Timing.** The median of three sets of buffers, with versions taking turns. It turned out late that whichever
  version ran right after plain tinygrad looked up to 10% slower on NVIDIA. That inflated the gains agents saw in
  rounds 1, 3 and 4. All results on this page except the setup table were timed again after the fix. The
  example round above wasn't.
- **Ten starts.** The 8 practice and 9 new programs were timed again at the end on both chips, each in ten fresh
  starts, with plain tinygrad, ours and PyTorch, tinygrad's default settings and the same passes. Three starts came
  first. Then ten was chosen because of the noise, seven were added, and it stopped there. Averages, with the lowest
  and highest start in brackets:

| Ten starts | Intel, vs plain | vs PyTorch | NVIDIA, vs plain | vs PyTorch |
|---|---|---|---|---|
| Four new attention types | 2.09x (2.06 to 2.11) | 1.33x (1.30 to 1.42) | 2.08x (2.02 to 2.12) | 1.51x (1.44 to 1.55) |
| Five new sizes of known types | 2.56x (2.53 to 2.61) | 1.27x (1.24 to 1.32) | 1.98x (1.95 to 2.01) | 0.63x (0.59 to 0.69) |
| All nine new programs | 2.34x (2.31 to 2.35) | 1.30x (1.27 to 1.34) | 2.02x (1.99 to 2.05) | 0.93x (0.88 to 0.98) |
| Practice programs | 3.54x (3.50 to 3.59) | 1.32x (1.29 to 1.35) | 2.99x (2.97 to 3.08) | 0.86x (0.84 to 0.92) |

- **The first run** is kept in [results](../results/). It gave these averages: new programs 2.27x over plain tinygrad
  and 1.25x against PyTorch on Intel, 2.08x and 0.98x on NVIDIA. Practice programs 3.47x and 1.31x on Intel, 3.15x and
  0.91x on NVIDIA.
- **Two speeds.** On NVIDIA, a few programs land on one of two speeds each time they start. Plain tinygrad was 10% to
  15% slower in one or two of the ten starts on cosine, normal and normal with small heads, and the first run had
  caught the slow speed on all three. PyTorch's Gated DeltaNet token varies most, by up to 78% between starts. The
  pass tables, the chart over time, BEAM and the whole model still come from single runs, so their NVIDIA numbers can
  be off by about as much as the first run's.
- **Machine.** Core Ultra 7 255HX (its built-in GPU, driver 26.44.40734.8) and RTX 5060 Laptop (driver 617.71), in
  WSL2. tinygrad 0.15.0, PyTorch 2.16.0. The settings and commands are in each file in [results](../results/).
- **A bug a fresh install found.** tinygrad saves work on disk without knowing which passes were on, so plain and
  improved kernels could get mixed up. The compiler now turns that cache off, and a test covers it. The ten starts
  used default settings, and everything else was measured with it off.
- **Tokens.** 859k for the six setup runs and 775k for the four rounds. The first ten agents weren't counted.

To repeat it (`--torch` is a Python that has PyTorch, and `--held-out` runs the new programs):

```
python evaluate.py --chip nvidia --torch path/to/python
python evaluate.py --chip nvidia --torch path/to/python --held-out
python charts.py
```

**Added after these results.** Ten checks with sizes that are only known while the program runs, checks of Gated
DeltaNet over many tokens, and a tiny language model. The check counts above don't include them. Also new: if a change
leaves a program's compiled code exactly the same, its speed counts as unchanged. A test of the loop had rejected a good
change because of 5% of timing noise on a program it didn't touch.

**The first round where the loop did everything.** `even_sizes` crashed on the ten new checks, on both chips. The loop
found that by itself, wrote the report and the prompt, and a new subagent of Claude Code got only that prompt. Its first
hand-in was accepted. `even_sizes` and `one_kernel` now leave sizes alone that are only known while the program runs.
The GPU code of all 8 practice programs stayed the same, so no speed on this page changes. A person's Claude Code
session started the agent and noted its tokens: 137,586, as Claude Code reports it for a subagent. Its log adds up to
about 284k new tokens, plus 1.1 million read again from the cache. We don't know exactly how the first number is
counted. The agent worked in a copy without the held-out programs, and its log shows no attempt to read them.

**Cheating.** The passes run in the same process as the checks. So the checks catch mistakes, but they couldn't stop a
pass that was written to fool them. Every accepted change is also read for code that recognises a check or a program.

**Limits.** Two laptop GPUs, attention only, 16-bit numbers for most of the gains, one model as the agent.
