# What the agents tried

Back to the [README](../README.md). The ideas behind the passes, kept or not, by what they have in common. Gains are from the round that tried the idea, on
one chip, and for the programs named. Gains on NVIDIA from the first run (1.63x and 1.54x below) are up to 10% too high. Final results are in [EVALUATION.md](EVALUATION.md), [QWEN.md](QWEN.md), [NPU.md](NPU.md), [PYTORCH.md](PYTORCH.md#speed) and
[JAX.md](JAX.md#speed). Every hand-in with its verdict is in [the archive](archive/agent-notes.md).

## What worked

**Keep numbers on the chip.** Attention's own math is cheap, and moving its table of scores isn't.

| Idea | Where | Gain in its round |
|---|---|---|
| Softmax attention in one kernel, so that scores stay in registers | tinygrad, NVIDIA | 1.63x on average |
| Sigmoid attention in one kernel | PyTorch | 2.37x on average |
| Hand ordinary attention to cuDNN's single kernel | JAX, NVIDIA | 1.65x on average, timed again with tuning on. One program got 10.3x, the other attention programs 1.4x to 1.9x |
| A recurrent memory in one kernel, in registers through all tokens | tinygrad, NVIDIA | Qwen3.5-0.8B reads 3.99x faster |
| The same for a single token, updated in place | tinygrad, NVIDIA | writes 1.13x faster |
| Keep the old memory and a short list of changes, and read it once for all tokens | tinygrad, NPU | 1.66x on Gated DeltaNet, 16 tokens |
| Bias and GELU inside the matrix multiply, and smaller tiles for what is left over | PyTorch | 1.15x on average |

**Skip what a mask hides.**

| Idea | Where | Gain in its round |
|---|---|---|
| Work out from the mask's formula which blocks are hidden, and run their loop zero times | tinygrad, Intel | 1.21x on average |
| The same inside the one-kernel softmax | tinygrad, NVIDIA | 1.21x on average: causal 1.40x, sliding window 2.58x |
| A first and a last key for each query | PyTorch, sigmoid | part of the 2.37x above |

Skipping isn't free: 0 times an infinity or a NaN is NaN, so each of these passes has to look for such numbers first. That look was once the slowest step of a whole
program ([the KV cache](EVALUATION.md#a-round-for-the-kv-cache)).

**Let lanes and tokens share what they read.**

| Idea | Where | Gain in its round |
|---|---|---|
| Lanes side by side along a row reuse each read for several rows and tokens | tinygrad, NVIDIA | reads 2.28x and writes 1.76x faster |
| 16 tokens share each weight, in place of 8 | tinygrad, NVIDIA | reads 1.04x faster |
| Cancel divisions by a length that is only known at run time, so that other passes see the loops | tinygrad, NVIDIA | reads 1.21x faster |
| Share rows whose length is only known at run time | tinygrad, NVIDIA | writes 1.05x faster |
| Round awkward sizes up to whole tiles | tinygrad, both GPUs | 1.27x on Intel, 1.54x on NVIDIA |

**Use the chip's fast units, without losing exactness.**

| Idea | Where | Gain in its round |
|---|---|---|
| Split 32-bit numbers into two 16-bit halves for the matrix units | tinygrad, NVIDIA | reads 1.19x faster |
| Numbers that don't fit get a round of their own on the matrix units | tinygrad, NVIDIA | reads 1.14x faster, after repairs that had cost more than that |
| The NPU's softmax on half the scores, squared, so that small weights survive | tinygrad, NPU | 1.42x on average |
| The size of a row with the NPU's own abs and divide | tinygrad, NPU | 1.18x on average |

## What didn't work

| Idea | Where | Result |
|---|---|---|
| The NPU's softmax as it is | tinygrad, NPU | 1.32x, then withdrawn: weights below 2 ** -14 become 0 |
| Larger teams, or more rows per lane, for big multiplies | tinygrad, NVIDIA | 0.96x to 1.02x in four tries |
| Solve all columns of a recurrent memory together | tinygrad, NPU | 0.93x and 0.91x. Removing small steps alone gained nothing |
| Move or join single multiplies by a number | tinygrad, NPU | 1.00x, and two versions gave wrong answers |
| Join several tables for one multiply | tinygrad, NPU | 0.86x on softmax attention |
| Pick a token's scale from 64 of its numbers | tinygrad, NVIDIA | 1.07x, and it could lose small numbers next to large ones. Repaired, at a cost in speed |
| Other tile shapes for a plain matrix multiply | PyTorch | 12 shapes, all about as fast as NVIDIA's library |

**What they have in common:** fewer steps in the code aren't fewer seconds. Most ideas that gained removed trips to memory. Removing arithmetic alone mostly didn't help.

## What is open

- **Causal masks on NVIDIA,** tinygrad: 9/16 of the scores are still computed at 1,024 tokens. Smaller blocks would skip more and share less.
- **Masks that are added or come from memory** are computed in full in tinygrad on NVIDIA.
- **Short prompts and single tokens** of Qwen: many small kernels are left. When we last measured it, about a third of the time of a written token went
  to starting them and not to their work.
- **Skipping a key range with gaps** in PyTorch's sigmoid attention, and 32-bit inputs there.
- **Sigmoid and linear attention in JAX** on NVIDIA, because cuDNN's kernel always does a softmax.
- **More than 1,024 keys on the NPU,** where the squared softmax was up to 1.06% off in simulation, with 2,048.
