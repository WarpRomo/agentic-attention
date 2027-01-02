# The evaluation in full

Back to the [README](../README.md). How sure we are of each main claim is in [CLAIMS.md](CLAIMS.md). The passes are explained in [PASSES.md](PASSES.md).

**Machine:** GPUs: the one built into an Intel Core Ultra 7 255HX, and an NVIDIA RTX 5060 Laptop. NPU: the one in the same
Intel chip. The only CPU times are [the ones for JAX](JAX.md).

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
`causal-1000-tokens`, which was added late. PyTorch runs without `torch.compile`, and gets the faster of its built-in attention and the same formula
written out. Both tables are medians of ten fresh starts ([practice](../results/repeat.json),
[new](../results/repeat-held-out.json)).

**NVIDIA against PyTorch at its best** (ms). That is the fastest of three ways: as it is, with `torch.compile`, or with
FlexAttention, PyTorch's own way to skip hidden blocks. Its `max-autotune` mode wasn't timed here. On sigmoid attention it's much faster than `torch.compile`
([PYTORCH.md](PYTORCH.md#speed)), so ours may well be slower there too.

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
| Intel GPU, 1,024 tokens | 620 ms | 201 ms | 3.08x |
| Intel GPU, 1,000 tokens | 651 ms | 221 ms | 2.94x |
| NVIDIA GPU, 1,024 tokens | 20.9 ms | 17.2 ms | 1.22x |
| NVIDIA GPU, 1,000 tokens | 101.1 ms | 80.6 ms | 1.25x |

NVIDIA gains little because attention is a small part of the time there. Most goes to the model's other matrix
multiplies, which the passes barely change.

## The rounds on Qwen

Seven rounds on Qwen3.5-0.8B, on the RTX 5060, with random weights. Six were accepted. The loop stopped before the
eighth, because it could have passed the limit of 2 million tokens. [The log](../results/qwen.json)

![Tokens per second after each round](../results/qwen.svg)

The chart and this table come from afterwards: every version again, in five fresh starts and a random order
([all runs](../results/nvidia-qwen3.5-0.8b.json)). Reading is a prompt of 1,024 tokens at the version's best chunk size,
writing is 32 tokens, and times are medians in ms.

| Version | Lines | Reading | Writing | Tries | Minutes | Tokens: as reported | New in the agent's log |
|---|---|---|---|---|---|---|---|
| Plain tinygrad | | 4,294 | 687 | | | | |
| Before | 921 | 4,266 | 707 | | | | |
| Round 1, `share_reads` | 990 | 1,846 | 393 | 1 | 23 | 226,276 | 699,983 |
| Round 2, `recurrent` | 1,196 | 454 | 400 | 2 | 132 | 337,899 | 1,351,544 |
| Round 3, `growing_length` | 1,294 | 376 | 397 | 2 | 29 | 249,817 | 496,661 |
| Round 4, nothing accepted | | | | 3 | 52 | 150,232 | 702,125 |
| Round 5, `share_reads` | 1,316 | 359 | 393 | 1 | 22 | 164,380 | 279,352 |
| Round 6, `two_halves` | 1,498 | 290 | 398 | 2 | 25 | 317,153 | 644,017 |
| Round 7, `one_token` | 1,617 | 287 | 365 | 1 | 23 | 264,940 | 538,871 |

- **Cost.** 1.71 million tokens as Claude Code reports them for subagents, or 4.71 million new ones by the agents' logs,
  plus 19.7 million read again from the cache. That is 285k reported tokens and 51 minutes per accepted change.
- **What was sent back.** Round 2's first version slowed writing to 0.966x. Round 3's crashed on the real model after
  passing every check. Round 4 tried three layouts for large matmuls: 0.97x, 1.016x and 0.97x. Round 6's first version
  crashed when a tensor is multiplied by itself.
- **Close verdicts.** Rounds 5 and 7 were decided by luck. The loop then timed a close call a second time and only the
  second counted. For both, the first timing would have sent the change back. The five starts confirm both gains: 1.05x
  for reading and 1.09x for writing (the loop had said 1.04x and 1.11x), with no overlap between the slowest start after
  and the fastest before. The loop now adds more starts to a close call and uses all of them.
- **A disturbed round.** Another program was using the GPU during the first timing of round 2, and the loop accepted a
  version that made writing slower. The check for other programs was fixed, that version was judged again and sent back, and the agent
  went on.
- **Steps outside the loop.** [The log](../results/qwen.json) lists them. One made judging faster, one judged the disturbed
  round again and fixed that part of the loop, and three added checks, each because an agent's lesson said something
  wasn't covered. The rules for accepting stayed the same. No pass was written or fixed there.
- **Right answers.** 461 of 461 checks passed per chip with the practice programs, and 455 of 455 with the held-out
  ones, each with 200 random programs. With the real weights the text is the same as plain tinygrad's in 5 of 5
  prompts, 64 tokens each. This is testing, not proof.
- **Precision.** `two_halves` has 2 to 4 times plain tinygrad's error in most of our checks, still around 1 part in 10
  million, because it keeps about 22 of 24 bits.
- **Hidden files.** The agents worked in a copy without the held-out programs. Their logs show no attempt to read them.

**Held out.** The first 4 layers of Qwen3.5-4B, and five recurrent programs. No agent saw them:

| | Plain | Before | After |
|---|---|---|---|
| Qwen3.5-4B, 4 layers: reading, tokens per second | 674 | 678 | 5,997 |
| Qwen3.5-4B, 4 layers: writing, tokens per second | 44.2 | 43.9 | 95.4 |
| Gated DeltaNet, 12 tokens | 0.73 ms | 0.74 ms | 0.29 ms |
| Gated DeltaNet, 16 tokens, small heads | 0.72 ms | 0.72 ms | 0.29 ms |
| Gated DeltaNet, 24 tokens | 0.92 ms | 0.91 ms | 0.27 ms |
| Kimi Delta Attention, 16 tokens | 0.73 ms | 0.73 ms | 0.58 ms |
| Retention, 16 tokens | 0.53 ms | 0.54 ms | 0.22 ms |

**The other attention programs on this page** compile to exactly the same code before and after these rounds, on both
chips. So their times above still hold.

### Four more rounds

These rounds aimed at the gap to llama.cpp, on the same model with random weights. The loop now also times a prompt of 120
tokens, which doesn't fill whole chunks. All four were accepted at the first hand-in. [The log](../results/qwen-gap.json)

| Round | What changed | Reading 1,024 tokens | Reading 120 | Writing 32 | Minutes | Tokens: as reported | New in the agent's log |
|---|---|---|---|---|---|---|---|
| 1 | `recurrent`: one written token in one kernel, state updated in place | 289 to 286 ms | 129 to 120 | 372 to 330 | 103 | 232,360 | 1,722,514 |
| 2 | `neighbours`: lanes share rows of run-time length. `two_halves`: only from 64 tokens | 287 to 282 | 121 to 110 | 329 to 312 | 54 | 179,235 | 338,080 |
| 3 | `recurrent`: a real loop over the tokens | same code | 110 to 106 | same code | 62 | 240,897 | 690,554 |
| 4 | `recurrent`: that loop also at 128 tokens at once | 283 to 239 | 110 to 109 | same code | 30 | 187,841 | 328,448 |

Each pair was timed side by side in that round, so compare within a cell.

- **Why the loop helps** isn't measured. The agent's guess is that the code for 128 tokens written out didn't fit the
  GPU's instruction cache. Local memory per team also shrank in the same change.
- **Round 3 missed its own goal.** It was meant for 128 tokens at once, where keys and state have the same shape, and the
  pass mixed them up and fell back to the old code. The agent wrote that down, and the next one solved it. Its lesson also
  named a missing check, which we added.
- **Steps outside the loop:** that check, and two clearer rules in the prompt. No pass was written or fixed there.
- **Right answers.** All 1,992 checks pass, practice and held-out on both GPUs, and with the real weights the text is the
  same as plain tinygrad's in 5 of 5 prompts, at 16 and at 128 tokens at once.
- **Single attention programs** compile to the same code as before on both chips, so their times on this page still hold.

**Six rounds later,** mostly for right answers. Round 5 was faster, but reading its code showed that it could lose small numbers next
to large ones. The rounds after it repaired that, and then what [two agents that look for wrong answers](LOOP.md) found. Random weights, as the
loop measured them, so only the trend counts:

| Round | What changed | Hand-ins | Reading 1,024 tokens, per second | Minutes | Tokens: as reported | New in the agent's log |
|---|---|---|---|---|---|---|
| 5 | `two_halves`: picks a token's scale from 64 of its numbers | 2 | 4,524 | 127 | 186,759 | 719,869 |
| 6 | `two_halves`: scales by an ordinary number, not the largest | 1 | 4,427 | 33 | 105,955 | 222,072 |
| 7 | `two_halves`: scales by a small number, and keeps the second half finer | 1 | 2,787 | 18 | 127,124 | 218,938 |
| 8 | `two_halves`: numbers that don't fit get extra rounds on the matrix units | 1 | 3,171 | 133 | 290,608 | 2,408,814 |
| 9 | `two_halves`, `intel_matmul`: multiply in the program's order. `recurrent`: one crash | 1 | same code | 157 | 152,015 | 572,909 |
| 10 | `recurrent`: another crash | 1 | same code | 86 | 110,789 | 269,577 |

The minutes include waiting for other work on the same laptop.

**Held out again.** The first 4 layers of Qwen3.5-4B, which no agent saw, with random weights and 128 tokens at once. Medians of
eight fresh starts per version in a random order ([all starts](../results/qwen-gap-4b-starts.json)). Plain tinygrad is from
[another run](../results/qwen-gap-held-out.json) with three:

| Tokens per second | Plain | Before these rounds | After | Gain from these rounds |
|---|---|---|---|---|
| Reading 1,024 tokens | 674 | 5,820 | 6,521 | 1.12x |
| Reading 120 tokens | 341 | 1,071 | 1,107 | 1.03x |
| Writing 32 tokens | 44 | 91 | 100 | 1.10x |

- **Starts differ.** After the rounds, writing varied by 13% between starts, so the last two rows aren't exact.
- **At 32 tokens at once** reading didn't change (1.00x), and writing got 1.08x faster.
- **Three starts misled us.** With three, 120 tokens looked 4% slower. Partly because of that, the loop now also times a second
  model, with layers 3,072 wide, and rejects what makes it more than 3% slower. That is still a good rule, but the slowdown
  behind it wasn't real.

### Prompt length and chunk size

**Before the fix.** A prompt is read in chunks. After round 7, tokens that didn't fill the last chunk were read one at a
time. The loop only timed 1,024 tokens, so it missed two things. With random weights:

| Reading, tokens per second | Plain, 16 at once | After round 7: 16 | 32 | 64 | 128 at once |
|---|---|---|---|---|---|
| 1,024 tokens | 238 | 790 | 1,434 | 2,586 | 3,568 |
| 1,000 tokens | 237 | 771 | 1,297 | 1,332 | 780 |
| 100 tokens | 219 | 704 | 1,039 | 299 | 118 |

- **Leftover tokens were costly.** At 128 at once, 1,000 tokens left 104 single ones, and a prompt of 100 tokens was
  slower than in plain tinygrad.
- **Round 6 made small chunks slower:** 1,024 tokens went from 885 to 1,294 ms at 16 at once, and from 590 to 715 ms at
  32.

**Now.** What is left after the last whole chunk goes in smaller chunks down to 16, and only the last 15 or fewer tokens
one at a time. This is the same for both versions. Medians of five fresh starts with the real weights. The table also has
the four later rounds, but not the six after them, with which 100 tokens or more take 6 to 16% longer:

| Reading, tokens per second | Plain, 16 at once | Ours: 16 | 32 | 64 | 128 at once |
|---|---|---|---|---|---|
| 1,024 tokens | 231 | 1,152 | 1,776 | 2,580 | 4,045 |
| 1,000 tokens | 228 | 1,072 | 1,591 | 2,204 | 3,080 |
| 700 tokens | 221 | 1,038 | 1,453 | 1,874 | 2,520 |
| 500 tokens | 233 | 1,136 | 1,631 | 2,197 | 2,904 |
| 300 tokens | 208 | 920 | 1,205 | 1,475 | 1,745 |
| 100 tokens | 213 | 928 | 1,199 | 1,411 | 1,450 |
| 30 tokens | 91 | 247 | 246 | 248 | 253 |
| *Writing 32 tokens* | 44 | 99 | 97 | 96 | 101 |
| *Compile time* | 12 s | 11 s | 20 s | 29 s | 42 s |

- **Before the four later rounds,** the version with 128 at once read 1,024 tokens at 3,246 to 3,460 per second and wrote
  83 to 91, in two other runs. Plain tinygrad's own speed differed by up to 7% between those runs.
- **Plain tinygrad** reads one token at a time by default for this model on NVIDIA. On some AMD GPUs it has hand-written
  kernels for it, which we haven't measured.

`python evaluate.py --chip nvidia --model qwen3.5-0.8b --only prompts --weights Qwen3.5-0.8B-BF16.gguf` times
these lengths and chunk sizes, and without `--weights` with random ones. Every start is in [the results](../results/nvidia-qwen3.5-0.8b.json).
The loop now also times a prompt of 120 tokens in every round.

GPU memory was 1.7 GB in every version, about the size of the weights.

### Next to llama.cpp

llama.cpp has its own hand-written kernels for this model. We ran v1.2.0 (build 13368, commit 7b923e60a, the official
CUDA 13.5 build) on the same RTX 5060 with the same 16-bit weights file, and every layer on the GPU. Medians of five
fresh starts per version. Plain tinygrad and ours were measured after all rounds
([all starts](../results/qwen-repaired.json)), and llama.cpp in an earlier run. For llama.cpp this is the fastest of three
settings at each length. Ours reads 128 at once:

| Tokens per second, real weights | Plain tinygrad | Ours | llama.cpp | llama.cpp against ours |
|---|---|---|---|---|
| Reading 1,024 tokens | 236 | 3,453 | 11,484 | 3.3x |
| Reading 1,000 tokens | 232 | 2,741 | 10,966 | 4.0x |
| Reading 700 tokens | 228 | 2,277 | 9,874 | 4.3x |
| Reading 500 tokens | 236 | 2,566 | 8,755 | 3.4x |
| Reading 300 tokens | 215 | 1,672 | 6,441 | 3.9x |
| Reading 100 tokens | 216 | 1,349 | 10,413 | 7.7x |
| Reading 30 tokens | 93 | 246 | 4,176 | 17.0x |
| Writing 32 tokens | 45 | 96 | 165 | 1.7x |

- **The three settings:** its default of 512 tokens at once, 2,048 at once, and 512 without its fused softmax attention.
  Their medians are within 10% of each other at every length, but one setting can differ by 1.6x between two starts.
- **Writing isn't quite the same work.** llama.cpp's own benchmark takes a random token where we pick the likeliest one,
  which saves it a little.
- **Before the four later rounds** the gap was 3.6x at 1,024 tokens, 8.3x at 100 and 2.1x at writing.

**Where our time went before the four later rounds,** from timing every kernel of one step, with random weights:

- **Leftover tokens.** At 30 tokens we read 16 at once and then 14 one at a time. llama.cpp reads any number at once.
- **Many small kernels.** Writing one token takes 366 of them. Alone they add up to 7.8 ms, but a token takes 12.1 ms, so
  about a third of the time isn't spent in the kernels' own work.
- **Reading 128 tokens** is mostly matrix multiplies and the recurrent memory: the kernels add up to 36.7 ms of about
  39.4 ms per chunk. The recurrent kernel alone is 7.3 ms.

**What llama.cpp's choices are worth to it.** Two of them can be switched off without changing its code. Medians of three
fresh starts in ms, all with 512 tokens at once and fused attention ([all starts](../results/llama-cpp-choices.json)):

| | As it is | Launches not recorded | Multiplies in 32 bits | Both |
|---|---|---|---|---|
| Reading 1 token | 5.6 | 7.0 | 5.6 | 7.1 |
| Reading 30 tokens | 7.4 | 9.4 | 10.9 | 13.2 |
| Reading 100 tokens | 9.5 | 12.7 | 17.3 | 19.7 |
| Reading 128 tokens | 10.3 | 13.3 | 18.2 | 20.6 |
| Reading 256 tokens | 43.8 | 48.1 | 58.3 | 60.2 |
| Reading 1,024 tokens | 91.7 | 92.2 | 130.6 | 132.3 |
| Writing one token | 5.8 | 6.5 | 5.8 | 6.8 |

- **Multiplies in 16 bits (bf16)** matter for reading: without them 1,024 tokens take 1.42x as long. Writing doesn't change.
- **Recorded launches** (CUDA graphs) save about 1.4 ms on one token. At 1,024 tokens there's no clear difference.
- **Neither explains most of the gap.** With both off, llama.cpp still reads 1,024 tokens in 132 ms, and we take 297 ms
  (from another run).
- **Not explained yet:** reading 256 tokens takes it 4.3x as long as 128.

```
python evaluate.py --chip nvidia --model qwen3.5-0.8b --only prompts --weights Qwen3.5-0.8B-BF16.gguf \
    --llama <folder with llama.cpp>
```

## A repair for programs with a cache

Models that write text keep the keys and values of earlier tokens in a table. How much of it is filled is only known when
the program runs. The checks had 21 such programs. We added 8 more, 5 of them crashed on NVIDIA, and a repair round started
([its log](../results/cache-repair.json)).

- **The cause of three crashes.** The code that launches a kernel works out how often to start it. It can't do
  `filled * 4 + 16` in one step, and `shared_heads` could make tinygrad ask for that. The agent now moves loops of
  unknown length to the front, where they aren't multiplied by others.
- **The other two weren't a pass's fault.** Plain tinygrad 0.15.0 crashes on them too. Our checks blamed the passes, so the
  first hand-in was sent back although it was right, and the agent spent two more on something no pass could fix. The
  checks now skip a program that plain tinygrad can't run, and print its name. Then the first hand-in was judged again and
  accepted. Both are in the log as steps outside the loop.
- **Another check was too strict.** One random program gave NaN where plain tinygrad was off by more than the number
  itself. That counted as wrong, also with the older passes. It no longer does.
- **Cost:** three hand-ins, 233,650 tokens as reported and 452,884 new in the agent's log. No practice program got faster
  or slower, and Qwen3.5-0.8B's kernels didn't change.
- **What it changed in the loop.** The agent couldn't see the kernel that crashed and guessed wrong. Agents now have a
  command for that, [look.py](../look.py).

## A round for the KV cache

Our own passes made programs with a KV cache slower on the Intel GPU, in one case 9 times. One agent got the loop's report and no hints, and its
first hand-in was accepted ([its log](../results/cache-round.json)).

| Program, Intel GPU | Before | After |
|---|---|---|
| 1 new token | 6.48 ms | 1.25 ms |
| 1 new token, cache nearly full | 12.63 ms | 2.06 ms |
| 8 new tokens | 42.82 ms | 2.29 ms |
| 8 new tokens, separate heads | 67.55 ms | 2.15 ms |

- **How much is real gain:** compared with plain tinygrad, the four went from 0.43x to 5.0x on average. Much of the gain in the last two
  rows is our own slowdown going away.
- **Other cases:** the agent never saw 2 or 32 new tokens. On the Intel GPU they got faster too. [All cases](PASSES.md#with-a-kv-cache)
- **Everything else** kept exactly the same code: the other practice programs on both GPUs, and on NVIDIA also all programs with a
  cache and Qwen3.5-0.8B.
- **Right answers:** all 542 checks with the practice programs on Intel and 540 on NVIDIA passed. With the new ones it was 532 and 530. Each has 200 random programs.
  [agentic-compute-proofs](https://github.com/WarpRomo/agentic-compute-proofs) also compared `skip_masked` with its proved rules, and it
  followed them on all 57 programs it tried.
- **Cost:** 163,313 tokens as reported and about 1.0 million new in the agent's log. It took 91 minutes, and for 58 of them the hand-in
  waited behind another project's stuck job.
- **Steps outside the loop:** choosing the cache programs as the target, and ending the run after one round.

## The rounds on an Intel NPU

### The first seven, on small programs

Seven rounds on the NPU of a Core Ultra 7 255HX, on [five programs](../npu.py) small enough for it. One pass stayed.
All times compare the NPU with itself, running plain tinygrad's graph through OpenVINO 2026.5.1. Medians of five fresh
starts, in ms ([all starts](../results/npu-starts.json)):

| | Plain | With `small_changes`, kept | Also with `native_softmax`, withdrawn |
|---|---|---|---|
| Gated DeltaNet, 16 tokens | 10.32 | 6.32 (1.63x) | 6.32 |
| Gated DeltaNet, one token | 0.60 | 0.60 | 0.60 |
| Softmax attention, 1,024 tokens | 18.15 | 18.13 | 9.70 |
| The same, causal | 21.55 | 21.53 | 14.19 |
| Linear attention, 1,024 tokens | 2.71 | 2.70 | 2.22 |
| *Average speedup* | | *1.10x* | *1.41x* |

- **Why `small_changes` is faster.** The memory is a table that each token fades and adds a column times a row to. Plain
  tinygrad goes through the whole table several times per token. The pass keeps the old table and a short list of
  changes, reads the old table for all tokens in one matrix multiply, and writes the new one once.
- **Held out.** On three other sizes of Gated DeltaNet it is 1.66x to 1.68x faster (one start each). Kimi Delta
  Attention and Retention don't match and stay the same.
- **On the GPUs.** The same trick makes four sizes of Gated DeltaNet 1.8x to 2.3x faster on the Intel GPU, where no pass
  did that yet. It adds little on NVIDIA, where `recurrent` already does the work. This is one start with the copy
  described below. The pass isn't switched on for the GPUs.
- **Why `native_softmax` was withdrawn.** It gave each softmax to OpenVINO as one operation in place of seven. But the
  NPU's softmax returns 0 for every weight below 6.1e-5 (2 ** -14, the smallest normal 16-bit number), and tinygrad's
  seven steps keep them. With an infinity in `v` that gave NaN where infinity is right. After three repair rounds every
  check passed. Then a test on held-out programs found an error of 1.2% with 2,048 keys, against 0.07% without the pass.
  Most weights are small when there are many keys. There is a check for that now, and the pass fails it.

| Round | What came of it | Tries | Minutes | Tokens: as reported | New in the agent's log |
|---|---|---|---|---|---|
| 1 | `small_changes` accepted | 1 | 11 | 192,659 | 233,889 |
| 2 | Nothing | 3 | 105 | 160,680 | 164,157 |
| 3 | `native_softmax` accepted, later withdrawn | 2 | 29 | 137,690 | 151,781 |
| 4 | Nothing | 2 | 17 | 178,243 | 221,469 |
| Repair 1 | Nothing: wrong answers | 3 | 22 | 193,915 | 259,691 |
| Repair 2 | Nothing: right, but judged too slow | 3 | 28 | 178,283 | 190,174 |
| Repair 3 | Both passes repaired and accepted | 1 | 14 | 142,023 | 295,316 |

Minutes include waiting between steps. Logs: [the four rounds](../results/npu.json), [the
repairs](../results/npu-repair.json).

- **What the loop had wrong.** These rounds found more faults in the loop than in the passes. A program that a pass made
  untranslatable was skipped, not counted as wrong, which hid part of repair 3 from its checks. Repairs were compared
  with the speed of the wrong passes they replaced. And a repair's agent didn't get earlier repairs. All three are fixed.
- **Rounds left out of the stopping rule.** Round 2, because its agent couldn't use OpenVINO's own operations yet, and
  repair 2, because of the speed comparison above.
- **An agent reported the fault.** Round 4's agent stopped after a random check failed, because new random programs might have
  passed by luck, and wrote that the pass from round 3 probably had the same fault. It did.
- **Steps outside the loop.** The logs list them: ten, on the loop and its checks. No pass was written or fixed there.
  Withdrawing `native_softmax` was also decided outside the loop.
- **Right answers.** 742 checks on the NPU, 500 of them random programs: none is wrong because of the pass. The NPU gets
  81 wrong with or without it, 73 of them with extreme numbers, and 20 can't be translated. A copy of
  the pass that uses none of OpenVINO's own operations was also checked on both GPUs, where the full checks can run:
  460 of 460 on each, held-out programs included.

### Softmax attention again, with questions

One round and one repair. The pass [softmax_trips](../passes/softmax_trips.py) came out of it. Medians of five fresh starts, 1,024
tokens, in ms:

| | Plain | With the pass | |
|---|---|---|---|
| Softmax, no mask | 16.6 | 11.3 | 1.46x |
| Softmax, causal | 20.0 | 15.2 | 1.31x |
| Softmax, grouped-query | 17.6 | 10.9 | 1.56x |

- **Why it's faster.** The table of scores doesn't fit in the NPU's own memory. Plain tinygrad's softmax goes over it about six times,
  the pass fewer times. Plain is tinygrad's softmax in separate steps, not Intel's own.
- **Why it's right this time.** Intel's softmax loses weights below 2 ** -14. The pass gives it half the scores and squares the
  result, so far smaller weights survive.
- **Right answers.** 527 checks on the NPU, 250 of them random programs: none is wrong because of the pass.
- **Held out** (one start each). It took effect in five programs: 1.34x with 768 tokens, 2.12x for grouped-query with 1,000
  tokens, 1.21x for causal with wide heads, 1.32x for a sliding window and 1.09x for causal with 512 tokens. In five others
  it changed nothing. Cosine attention didn't finish compiling, and ALiBi can't be translated for the NPU.
- **Where it does nothing:** more than 1,024 keys, fewer than twice as many keys as numbers per value
  (untuned), and one head with an added mask, where Intel's compiler stops with an error.

| Round | What came of it | Tries | Tokens: as reported | New in the agent's log |
|---|---|---|---|---|
| 1 | `softmax_trips` accepted | 3 | 187,697 | 680,071 |
| Repair | The error fixed by leaving those programs alone | 3 | 157,621 | 596,277 |

[What the questions did](LOOP.md#npu-softmax-with-questions)

### Four rounds on a layer of Qwen

`small_changes` made our own Gated DeltaNet faster and did nothing in Qwen3.5-0.8B, because the model divides rows by their
size in another way. So the next four rounds had one of its layers as their target, reading 16 tokens or 1. Medians of five
fresh starts for the layers and three for the whole model, in ms ([all starts](../results/npu-qwen-starts.json)):

| | Plain | Only `small_changes` | Only `whole_steps` | Both |
|---|---|---|---|---|
| One layer, 16 tokens | 13.01 | 9.02 (1.44x) | 11.31 (1.15x) | 6.77 (1.92x) |
| One layer, 1 token | 2.90 | 2.88 | 2.60 (1.12x) | 2.60 (1.11x) |
| All of Qwen, 16 tokens | 277.5 | | | 161.5 (1.72x) |
| All of Qwen, 1 token | 81.9 | | | 77.4 (1.06x) |

- **One token gains little.** The whole model's three starts for it range from 75.3 to 84.4 ms without the passes and from
  75.0 to 77.9 with them, and in one start the passes were slower.
- **Why it's faster.** `small_changes` now also recognizes rows divided the way language models do it. `whole_steps` finds
  the size of a row in about 9 steps instead of 15. Part of that gain is over [npu.py](../npu.py) and not over tinygrad:
  its translation wrote abs as six steps.
- **Held out** (one start each). The same layer with 8, 12 and 24 tokens is 1.60x, 1.78x and 2.04x faster. With
  Qwen3.5-4B's sizes it's 1.89x with 16 tokens and 1.09x with 1. Three other sizes of Gated DeltaNet are 1.64x to 1.66x.
  Attention with a sigmoid in place of softmax is 5.1x, from `whole_steps`: 23.7 to 4.6 ms. Kimi Delta Attention, Retention,
  a short causal program and a larger token of Gated DeltaNet stay the same.
- **Right answers.** 289 checks: 261 right with the passes, 27 wrong with or without them, 26 of those with extreme numbers.
  48 more can't be translated. The last one, a tiny layer with one token, failed at first: off by 0.028 at worst, against
  0.004. With 8 new inputs the passes were typically a little closer than plain tinygrad, so that was luck with rounding.
  A layer that fails by rounding alone is now judged on 16 new inputs together.
- **That didn't excuse the rejected ones.** Two hand-ins had been sent back by the older, stricter rule. On 8 new inputs
  each, both were 2 to 7 times further off at worst than plain tinygrad, every time.

| Round | What came of it | Tries | Tokens: as reported | New in the agent's log |
|---|---|---|---|---|
| 1 | `small_changes` recognizes Qwen, and a pass for sigmoid | 1 | 202,867 | 550,563 |
| 2 | A pass for the size of a row | 2 | 190,478 | 531,676 |
| 3 | Nothing faster. Two passes merged, 23 lines shorter | 3 | 229,762 | 1,158,097 |
| 4 | Nothing | 3 | 190,910 | 723,022 |

[Log of the run](../results/npu-qwen.json). Three of nine hand-ins were accepted.

- **Fewer steps didn't mean less time.** Round 3 removed over 100 small steps, by its own count, and gained nothing. With
  fewer still it was 0.91x. Both agents of the last two rounds asked for a report on the layer with 16 tokens, and the loop
  gave them the one with a single token.
- **What the loop had wrong.** It crashed on a pass that changes a model's layer, and once more after a hand-in that wasn't
  fast enough, which lost a verdict. Both hand-ins were judged again. It also picked the same target four times, because a
  round that only made passes shorter counted as progress. All of that is fixed, outside the loop. No pass was written or fixed there.

### A language model on the NPU

[npu_lm.py](../npu_lm.py) runs a model one step at a time, each layer as its own program. Token vectors are looked up
outside the NPU. Qwen3.5-0.8B with its real weights read 200 tokens of text, one at a time. The
reference is tinygrad on the RTX 5060:

| | tinygrad | Intel NPU, with the passes |
|---|---|---|
| Same likeliest next token | | 195 of 200 |
| Loss | 2.5227 | 2.5316 |
| Typical error of the scores | | 3.3% (median), 10.6% (worst) |

- **It's one text, and it's slow.** Reading takes about 0.7 s per 16 tokens, and preparing the programs a few minutes.
  The memories go back and forth through files between steps. Nothing about that has been made faster yet.
- **The passes don't cost accuracy here.** Without them it's 193 of 200, a loss of 2.5367, and 3.3% and 10.4%. In a shorter
  text read 16 tokens at a time, the typical error goes from 1.6% to 0.3% after 16 tokens and from 3.6% to 0.6% after 48.
- **Most of the error is from Gated DeltaNet.** With the right input, a softmax attention layer is within 0.1% and a
  Gated DeltaNet layer 0.1% to 2.5% off. The likely reason is that many small numbers in its tables round to 0 in 16
  bits.
- **Two faults on the way.** The NPU works in 16 bits, where the square of anything under about 0.0002 is 0, so models
  that divide rows by their size divided by 0. `sizes_in_16_bits` divides by the largest number first. And OpenVINO's
  compiler added two right tables to a wrong sum when their rows had been joined into one, which made Qwen 6% to 28% off
  in a shorter text. Keeping rows apart avoids that.

```
python npu_lm.py qwen3.5-0.8b --weights Qwen3.5-0.8B-BF16.gguf --context 256 --text 200 --passes
```

## Over time

![Speed and lines per version](../results/rounds.svg)

- **Start:** two passes written directly with Claude Code, outside the loop.
- **First agents:** ten short agent runs. Two of their passes were kept right away.
- **Merged:** the best ideas from all ten, combined into general passes. This too was done outside the loop.
- **Rounds 1 to 4:** one agent per round, through the agent loop. NVIDIA's jump in round 1 is `one_kernel`. After
  round 3 was accepted, two problems its checks had missed were fixed: a crash with partly changed masks, found by the
  tests, and a slowdown with masks read from memory, found by the agent.

The chart uses the first run, before the ten starts, and ends with round 4. It levels off. On new programs, rounds 3
and 4 added nothing on average. Round 4 fixed awkward sizes, which the averages don't include: causal attention with
1,000 tokens became 14x faster than plain tinygrad on Intel and 24x on NVIDIA.

- **Round 5,** on a fresh clone, after the Qwen rounds: `one_kernel` learned to skip scores that a mask hides. Causal
  went from 0.91 to 0.64 ms on NVIDIA and sliding window from 0.93 to 0.36. The agent built on a lesson that an earlier
  agent had left, which named this as an open idea. Intel's code didn't change.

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

Before the long run, six agents got the same task on the Intel GPU:

| Setup | Speedup on practice programs, two runs | Lines | Tokens |
|---|---|---|---|
| One try, no feedback | 1.39x, 1.40x | 220, 219 | 165k, 156k |
| Three tries, told why it failed | 1.40x, 1.40x | 204, 168 | 144k, 167k |
| The same, plus earlier lessons | 1.76x, 1.73x | 203, 195 | 114k, 113k |

Lessons helped most, though two runs each is little evidence. Two hand-ins were sent back, for programs at 0.95x and
0.96x. That is close to timing noise: timed again, the second came out at 0.99x and 1.01x. The original decisions stand
here, and after that the loop timed close calls twice, and now it adds more starts. [All runs](../results/setups.json)

## How it was tested

- **Right answers.** [checks.py](../checks.py) compares every answer with plain tinygrad's and with the exact one,
  worked out in 32 bits, or in 64 for very large 32-bit numbers on NVIDIA. Each value has to be the same kind (a number, NaN, infinity or minus infinity) as one of the
  two. The error may be at most 1.5 times plain tinygrad's plus a small margin, both at worst and typically. The checks
  cover odd sizes, masks from a formula or from memory, writing the answer over an input, huge numbers, infinities,
  NaNs, and random programs. With the practice programs, all 540 checks passed on NVIDIA and all 542 on Intel. With the
  new ones it was 530 and 532. Each has the same 200 random programs. This is testing, not proof.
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
  changed because of that run. Later held-out runs did lead to changes: a pass for the NPU was withdrawn, and the loop got a second
  model to time. Only its timings were repeated later, as below. The main Claude Code session, which merged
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
  starts, with plain tinygrad, ours and PyTorch. Three starts came first. Then ten was chosen because of the noise,
  seven were added, and it stopped there. NVIDIA was timed again after round 5 changed its code, ten starts at once.
  The new programs needed a second set of ten, because a script lost the first before anyone saw it. Averages, with the
  lowest and highest start in brackets:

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
- **A bug a fresh install found.** tinygrad saves work on disk without knowing which passes were on, so plain and
  improved kernels could get mixed up. The compiler now turns that cache off, and a test covers it. The ten starts
  used default settings, except NVIDIA's after round 5. Everything else was measured with it off.
- **Tokens.** 859k for the six setup runs and 775k for the four rounds. The first ten agents weren't counted.

To repeat it (`--torch` is a Python that has PyTorch, and `--held-out` runs the new programs):

```
python evaluate.py --chip nvidia --torch path/to/python
python evaluate.py --chip nvidia --torch path/to/python --held-out
python torch_times.py cuda --compile    # with PyTorch's Python, and --held-out for the new programs
python charts.py
```

**Added after these results.** Ten checks with sizes that are only known while the program runs, checks of Gated
DeltaNet over many tokens, and a tiny language model. The check counts above don't include them. Also new: if a change
leaves a program's compiled code exactly the same, its speed counts as unchanged. A test of the loop had rejected a good
change because of 5% of timing noise on a program it didn't touch.

**The first round where the loop did everything.** `even_sizes` crashed on the ten new checks, on both chips. The loop
found that by itself, wrote the report and the prompt, and a new subagent of Claude Code got only that prompt. Its first
hand-in was accepted. `even_sizes` and `one_kernel` now leave sizes alone that are only known while the program runs.
The GPU code of all 8 practice programs stayed the same, so no speed on this page changes. The main Claude Code
session started the agent and noted its tokens: 137,586, as Claude Code reports it for a subagent. Its log adds up to
about 284k new tokens, plus 1.1 million read again from the cache. We don't know exactly how the first number is
counted. The agent worked in a copy without the held-out programs, and its log shows no attempt to read them.

**Cheating.** The passes run in the same process as the checks. So the checks catch mistakes, but they couldn't stop a
pass that was written to fool them. Every accepted change is also read for code that recognises a check or a program.

**Limits.** Two laptop GPUs, attention and one family of language models, one coding agent (Claude Code).
