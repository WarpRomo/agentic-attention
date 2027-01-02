# All results for tinygrad

Back to the [README](../README.md). The results for [PyTorch](PYTORCH.md#speed) and [JAX](JAX.md#speed) have their own pages. How sure we are of each
main claim is in [CLAIMS.md](CLAIMS.md), and the passes are explained in [PASSES.md](PASSES.md).

| | |
|---|---|
| [Every number](#every-number) | 17 attention programs on two GPUs |
| [KV cache](#a-round-for-the-kv-cache) | New tokens on the Intel GPU |
| [Over time](#over-time) | Each version of the passes |
| [Agent setups](#comparing-agent-setups) | What feedback and lessons add |
| [Method](#how-it-was-tested) | Checks, timing and limits |
| [Qwen3.5-0.8B on NVIDIA](QWEN.md) | Each round, prompt lengths, and llama.cpp |
| [Intel NPU](NPU.md) | Small programs, a layer of Qwen, and the whole model |

**Machine:** the GPU built into an Intel Core Ultra 7 255HX, and an NVIDIA RTX 5060 Laptop.

## Every number

<!-- python charts.py prints these tables -->
**New types and sizes** (ms: plain tinygrad / ours / PyTorch)

| Program | Intel GPU | vs plain | vs PyTorch | NVIDIA GPU | vs plain | vs PyTorch |
|---|---|---|---|---|---|---|
| cosine | 38.4 / 17.8 / 19.5 | 2.15x | 1.09x | 2.22 / 1.02 / 0.86 | 2.19x | 0.85x |
| cross | 18.7 / 9.4 / 11.1 | 1.99x | 1.18x | 1.01 / 0.62 / 0.92 | 1.62x | 1.47x |
| alibi | 23.1 / 11.0 / 19.1 | 2.10x | 1.74x | 2.10 / 0.57 / 1.06 | 3.66x | 1.86x |
| sigmoid | 28.2 / 13.4 / 18.7 | 2.10x | 1.39x | 1.41 / 0.95 / 2.10 | 1.48x | 2.20x |
| normal-long | 93.2 / 22.3 / 28.4 | 4.19x | 1.28x | 4.67 / 0.98 / 0.70 | 4.78x | 0.72x |
| normal-odd-size | 32.6 / 13.2 / 14.4 | 2.47x | 1.09x | 2.04 / 0.67 / 0.47 | 3.03x | 0.70x |
| causal-short | 39.6 / 5.7 / 6.2 | 6.93x | 1.08x | 1.04 / 0.44 / 0.26 | 2.37x | 0.60x |
| linear-small-heads | 5.6 / 3.6 / 3.6 | 1.55x | 1.00x | 0.78 / 0.68 / 0.47 | 1.14x | 0.68x |
| gated-deltanet-token-big | 1.29 / 1.30 / 2.86 | 0.99x | 2.20x | 0.24 / 0.24 / 0.17 | 1.00x | 0.69x |
| **average** | | **2.34x** | **1.30x** | | **2.09x** | **0.97x** |

**Practice programs** (ms: plain tinygrad / ours / PyTorch)

| Program | Intel GPU | vs plain | vs PyTorch | NVIDIA GPU | vs plain | vs PyTorch |
|---|---|---|---|---|---|---|
| normal | 37.2 / 16.8 / 16.2 | 2.22x | 0.96x | 2.10 / 0.86 / 0.65 | 2.46x | 0.75x |
| normal-small-heads | 126.4 / 20.5 / 26.2 | 6.16x | 1.28x | 3.56 / 0.89 / 0.60 | 3.98x | 0.67x |
| causal | 75.6 / 10.7 / 10.8 | 7.08x | 1.01x | 2.43 / 0.64 / 0.43 | 3.82x | 0.67x |
| sliding-window | 157.6 / 7.1 / 38.3 | 22.30x | 5.41x | 4.49 / 0.35 / 1.36 | 12.65x | 3.84x |
| grouped-query | 40.9 / 19.4 / 16.5 | 2.11x | 0.85x | 10.77 / 0.92 / 0.72 | 11.75x | 0.79x |
| linear | 7.2 / 4.8 / 2.7 | 1.51x | 0.56x | 0.67 / 0.45 / 0.83 | 1.47x | 1.82x |
| gated-deltanet-token | 1.31 / 1.30 / 2.85 | 1.01x | 2.19x | 0.22 / 0.23 / 0.16 | 0.99x | 0.72x |
| causal-1000-tokens | 182.4 / 12.6 / 10.8 | 14.45x | 0.86x | 27.46 / 0.86 / 0.44 | 32.10x | 0.52x |
| **average** | | **3.54x** | **1.32x** | | **3.62x** | **1.04x** |

"vs" columns say how many times faster ours is, so below 1x means slower. Averages are geometric means, and leave out
`causal-1000-tokens`, a size that was added later. PyTorch runs without `torch.compile`, and gets the faster of its built-in attention and the same formula
written out. Both tables are medians of ten fresh starts ([practice](../results/repeat.json),
[new](../results/repeat-held-out.json)).

**NVIDIA against PyTorch at its best** (ms). That is the fastest of three ways: as it is, with `torch.compile`, or with
FlexAttention, PyTorch's own way to skip hidden blocks. Its `max-autotune` mode wasn't timed here. On sigmoid attention it's much faster than
`torch.compile` ([PYTORCH.md](PYTORCH.md#speed)), so ours may be slower there too.

| Program | PyTorch at its best | How | Ours | vs PyTorch |
|---|---|---|---|---|
| cosine | 0.71 | `torch.compile` | 1.02 | 0.69x |
| cross | 0.44 | FlexAttention | 0.62 | 0.71x |
| alibi | 0.37 | FlexAttention | 0.57 | 0.64x |
| sigmoid | 1.30 | `torch.compile` | 0.95 | 1.37x |
| normal-long | 0.68 | as it is | 0.98 | 0.69x |
| normal-odd-size | 0.44 | as it is | 0.67 | 0.65x |
| causal-short | 0.26 | as it is | 0.44 | 0.60x |
| linear-small-heads | 0.21 | `torch.compile` | 0.68 | 0.31x |
| gated-deltanet-token-big | 0.13 | `torch.compile` | 0.24 | 0.55x |
| normal | 0.63 | as it is | 0.86 | 0.73x |
| normal-small-heads | 0.59 | as it is | 0.89 | 0.66x |
| causal | 0.41 | as it is | 0.64 | 0.63x |
| causal-1000-tokens | 0.44 | as it is | 0.86 | 0.51x |
| sliding-window | 0.18 | FlexAttention | 0.35 | 0.52x |
| grouped-query | 0.67 | as it is | 0.92 | 0.73x |
| linear | 0.24 | `torch.compile` | 0.45 | 0.53x |
| gated-deltanet-token | 0.13 | `torch.compile` | 0.23 | 0.55x |

PyTorch is faster on 16 of the 17, and ours only on sigmoid attention. Ours reaches 0.65x of PyTorch's speed on average
on the nine new programs, and 0.62x on the seven practice ones (without `causal-1000-tokens`). Medians of
[three starts](../results/torch-compiled.json) for PyTorch and of ten for ours. On the Intel GPU, `torch.compile` didn't
run here, because a part of Intel's compiler isn't installed.

**Where ours is slower**
- **NVIDIA, against PyTorch without `torch.compile`:** most softmax attention without a mask (0.67x to 0.85x), and causal (0.67x, and 0.52x at
  1,000 tokens). Ours skips blocks of 64 queries by 64 keys that a causal mask hides, so it still computes 9/16 of the
  scores. One token of Gated DeltaNet is slower too (0.72x), and no pass helps it. On the new programs the worst is
  short causal attention (0.60x).
- **NVIDIA's practice average (1.04x) leans on one program.** Sliding window is 3.84x faster than PyTorch, and PyTorch
  is faster on 5 of the 7 programs in the average.
- **Intel GPU, linear attention against PyTorch (0.56x):** 60% of our time is one matrix multiply that no pass touches.
- **Intel GPU, 1,008 tokens:** 28 ms, against 11 for 1,024. [Sizes](../results/sizes.json)
- **The averages lean on few programs.** On Intel, sliding window (5.4x) and one token of Gated DeltaNet (2.2x) make up the lead
  over PyTorch on practice programs. PyTorch's built-in attention is slow there with any mask you pass in: 63 ms,
  against 26 without one (timed separately). So sliding window is compared with the written-out version, 38 ms.

**Against tinygrad's own search (BEAM, width 2, one run each).** Ours was faster on 15 of 16. BEAM won on the Gated
DeltaNet token on Intel (0.99 ms against 1.38). It searched for 2 to 5 minutes per program on Intel and 12 to 68
seconds on NVIDIA. A wider search wasn't tried.

**A whole model.** [This example](../examples/gpt2_size.py) has the sizes of GPT-2 small with random weights. It reads
a prompt and scores the next token:

| | Plain | Ours | Speedup |
|---|---|---|---|
| Intel GPU, 1,024 tokens | 620 ms | 201 ms | 3.08x |
| Intel GPU, 1,000 tokens | 651 ms | 221 ms | 2.94x |
| NVIDIA GPU, 1,024 tokens | 20.9 ms | 17.2 ms | 1.22x |
| NVIDIA GPU, 1,000 tokens | 101.1 ms | 80.6 ms | 1.25x |

NVIDIA gains little because attention is a small part of the time there. Most goes to the model's other matrix
multiplies, which the passes barely change.

## A round for the KV cache

Models that write text keep the keys and values of earlier tokens in a table, the KV cache. Our older passes made such programs slower on the Intel GPU, in one
case 9 times. An agent repaired that in one round, with its first hand-in and only the loop's report ([its log](../results/cache-round.json)).

| Program, Intel GPU | Before | After |
|---|---|---|
| 1 new token | 6.48 ms | 1.25 ms |
| 1 new token, cache nearly full | 12.63 ms | 2.06 ms |
| 8 new tokens | 42.82 ms | 2.29 ms |
| 8 new tokens, separate heads | 67.55 ms | 2.15 ms |

- **Against plain tinygrad,** the four went from 0.43x to 5.0x on average. Much of the gain in the last two rows is our own slowdown going away.
- **Other cases:** the agent never saw 2 or 32 new tokens. On the Intel GPU they got faster too. [All cases](PASSES.md#with-a-kv-cache)
- **Everything else** kept exactly the same code: the other practice programs on both GPUs, and on NVIDIA also all programs with a
  cache and Qwen3.5-0.8B.
- **Right answers:** all 542 checks with the practice programs on Intel and 540 on NVIDIA passed. With the new ones it was 532 and 530. Each has 200 random programs.
  [agentic-compute-proofs](https://github.com/WarpRomo/agentic-compute-proofs) also compared `skip_masked` with its proved rules, and it
  followed them on all 57 programs it tried.
- **Cost:** 163,313 tokens as reported and about 1.0 million new in the agent's log. It took 91 minutes, 58 of them waiting for the GPU.
- **Steps outside the loop:** choosing the cache programs as the target, and ending the run after one round.

**An earlier repair.** Eight more checks for programs with a cache showed five crashes on NVIDIA. Three came from `shared_heads`, and a repair round fixed them
([its log](../results/cache-repair.json)): three hand-ins, 233,650 tokens as reported and 452,884 new in the agent's log. No program got faster or slower. The other two
crash in plain tinygrad 0.15.0 as well, so they don't count against a pass.

## Over time

![Speed and lines per version](../results/rounds.svg)

| Version | What it is |
|---|---|
| Start | Two passes written directly with Claude Code, outside the loop |
| First agents | Ten short agent runs. Two of their passes were kept right away |
| Merged | The best ideas from all ten, combined into general passes outside the loop |
| Rounds 1 to 4 | One agent per round, in the loop ([log](../results/long-run.json)). NVIDIA's jump in round 1 is `one_kernel` |

The chart is from the first run, before the ten starts, and ends with round 4. On new programs, rounds 3 and 4 added nothing on average. Round 4 fixed awkward sizes,
which the averages don't include: causal attention with 1,000 tokens became 14x faster than plain tinygrad on Intel and 24x on NVIDIA.

**Round 5** came after the Qwen rounds ([log](../results/masks.json)). `one_kernel` learned to skip scores that a mask hides, an open idea from an earlier agent's lesson. Causal
went from 0.91 to 0.64 ms on NVIDIA and sliding window from 0.93 to 0.36. Intel's code didn't change.

**What the limit of 0.97x costs:** one hand-in was 1.60x faster on average, and was sent back because one program came out at 0.95x. The version accepted instead was 1.40x.

What the agents tried, kept or not, is in [IDEAS.md](IDEAS.md).

## Comparing agent setups

Before the long run, six agents got the same task on the Intel GPU:

| Setup | Speedup on practice programs, two runs | Lines | Tokens |
|---|---|---|---|
| One try, no feedback | 1.39x, 1.40x | 220, 219 | 165k, 156k |
| Three tries, told why it failed | 1.40x, 1.40x | 204, 168 | 144k, 167k |
| The same, plus earlier lessons | 1.76x, 1.73x | 203, 195 | 114k, 113k |

Lessons helped most, though two runs each are little evidence. Two hand-ins were sent back, for programs at 0.95x and 0.96x, which is close to timing noise: timed again, the second came out at 0.99x
and 1.01x. The original decisions stand here. [All runs](../results/setups.json)

## How it was tested

- **Right answers.** [checks.py](../checks.py) compares every answer with plain tinygrad's and with the exact one,
  worked out in 32 bits, or in 64 for very large 32-bit numbers on NVIDIA. Each value has to be the same kind (a number, NaN, infinity or minus infinity) as one of the
  two. The error may be at most 1.5 times plain tinygrad's plus a small margin, both at worst and typically. The checks
  cover odd sizes, masks from a formula or from memory, writing the answer over an input, huge numbers, infinities,
  NaNs, and random programs. With the practice programs, all 540 checks passed on NVIDIA and all 542 on Intel. With the
  new ones it was 530 and 532. Each has the same 200 random programs. This is testing, not proof.
- **Where ours differs from plain tinygrad.** When 16 bits overflow, or round a tiny weight to 0, plain tinygrad can
  give NaN where ours gives a number or infinity. In every case we found, ours matched the 32-bit answer.
- **Planted faults.** We put 14 faults into the passes on purpose, one at a time. The checks caught 9. After we extended them, they catch all 14.
- **Faults found later** in accepted passes are listed in [LOOP.md](LOOP.md#faults-in-accepted-passes).
- **New programs.** [held_out.py](../held_out.py) has four new attention types and five new sizes. It first ran after the passes were final, and nothing was changed because of
  that run. Later held-out runs did lead to changes: a pass for the NPU was withdrawn, and the loop got a second model to time.
- **Who knew them.** The first ten agents could have opened that file, and their transcripts show that none did. It was moved out before the setup runs and the four rounds. The Claude
  Code session that merged the passes also chose these programs, so it knew them. Grouped-query attention was held out at first. An agent thought of it by itself, so it
  moved to practice before any held-out run, and two new types were added.
- **Hints.** Each round's agent got a note on where to look. For round 1 it said that small attention kernels avoid
  storing the scores, which is Flash Attention's idea. Round 3 was asked to trim.
- **Timing.** The median of three sets of buffers, with versions taking turns. Whichever version ran right after plain tinygrad looked up to 10% slower on NVIDIA, which
  inflated the gains that agents saw in rounds 1, 3 and 4. All results on this page except the setup table are from after the fix.
- **Ten starts.** The 8 practice and 9 new programs were timed on both chips in ten fresh starts each, with plain tinygrad, ours and PyTorch. We began with three starts, chose ten
  because of the noise, and stopped there. NVIDIA was timed again after round 5 changed its code. The first ten starts of the new programs weren't
  saved, and nobody had seen them, so they were run again. Averages, with the lowest and highest start in brackets:

| Ten starts | Intel GPU, vs plain | vs PyTorch | NVIDIA GPU, vs plain | vs PyTorch |
|---|---|---|---|---|
| Four new attention types | 2.09x (2.06 to 2.11) | 1.33x (1.30 to 1.42) | 2.09x (2.07 to 2.10) | 1.50x (1.48 to 1.55) |
| Five new sizes of known types | 2.56x (2.53 to 2.61) | 1.27x (1.24 to 1.32) | 2.08x (2.06 to 2.10) | 0.68x (0.66 to 0.74) |
| All nine new programs | 2.34x (2.31 to 2.35) | 1.30x (1.27 to 1.34) | 2.09x (2.07 to 2.09) | 0.97x (0.95 to 1.02) |
| Practice programs | 3.54x (3.50 to 3.59) | 1.32x (1.29 to 1.35) | 3.62x (3.53 to 3.64) | 1.04x (1.02 to 1.10) |

- **The first run** is kept in [results](../results/). It gave these averages: new programs 2.27x over plain tinygrad
  and 1.25x against PyTorch on Intel, 2.08x and 0.98x on NVIDIA. Practice programs 3.47x and 1.31x on Intel, 3.15x and
  0.91x on NVIDIA.
- **Two speeds.** On NVIDIA, a few programs land on one of two speeds each time they start. Plain tinygrad was 10% to
  15% slower in one or two of the ten starts on cosine, normal and normal with small heads, before round 5, and the
  first run had caught the slow speed on all three. PyTorch's Gated DeltaNet token varies most, by up to 78% between
  starts. The pass tables, the chart over time, BEAM and the whole model still come from single runs, so their NVIDIA
  numbers can be off by about as much as the first run's.
- **Machine.** Core Ultra 7 255HX (its built-in GPU, driver 26.44.40734.8) and RTX 5060 Laptop (driver 617.71), in
  WSL2. tinygrad 0.15.0, PyTorch 2.16.0. The settings and commands are in each file in [results](../results/).
- **tinygrad's cache on disk** doesn't know which passes were on, so plain and improved kernels could get mixed up. The compiler turns it off, and a test covers that. The ten starts
  used default settings, except NVIDIA's after round 5. Everything else was measured with it off.
- **Tokens.** 859k for the six setup runs and 775k for the four rounds. The first ten agents weren't counted.

To repeat it (`--torch` is a Python that has PyTorch, and `--held-out` runs the new programs):

```
python evaluate.py --chip nvidia --torch path/to/python
python evaluate.py --chip nvidia --torch path/to/python --held-out
python torch_times.py cuda --compile    # with PyTorch's Python, and --held-out for the new programs
python charts.py
```

**Later additions.** Ten checks with sizes that are only known while the program runs, checks of Gated DeltaNet over many tokens, and a tiny language model. The check counts above
don't include them. If a change leaves a program's compiled code exactly the same, its speed counts as unchanged.

**The first round run entirely by the loop** repaired `even_sizes`, which crashed on those ten checks ([its log](../results/repair.json)). It was accepted with the first hand-in, for 137,586
tokens as reported and about 284k new in the agent's log. The code of all 8 practice programs stayed the same, so no speed on this page changed.

**Passes and checks share a process.** So the checks catch mistakes, but they couldn't stop a pass that was written to fool them. Every accepted change is also read for code that recognises a check or a program.

**Limits.** Two laptop GPUs, attention and one family of language models, one coding agent (Claude Code).
