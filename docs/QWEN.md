# Qwen3.5-0.8B on an NVIDIA GPU

Back to the [README](../README.md). A summary with charts is in [DESIGN.md](DESIGN.md#the-qwen-rounds).

Agents improved the tinygrad passes for a whole language model. Qwen3.5-0.8B mixes softmax attention with Gated DeltaNet, a recurrent kind.

- **Result:** reading 1,024 tokens is 14.7x as fast as in plain tinygrad, and writing 2.2x.
- **Limit:** llama.cpp, tuned by hand, reads them 3.3x as fast as ours ([every length](#next-to-llamacpp)).
- **How it got there:** seventeen rounds. Ten of the first eleven made it faster, and four of the last six repaired wrong answers.

**Machine:** RTX 5060 Laptop, driver 617.71, in WSL2, with tinygrad 0.15.0.

## The first seven rounds

Seven rounds on Qwen3.5-0.8B, on the RTX 5060, with random weights. Six were accepted. The run stopped
before an eighth, which could have passed the limit of 2 million tokens. [The log](../results/qwen.json)

![Tokens per second after each round](../results/qwen.svg)

The chart and this table are from a new timing of every version, in five fresh starts and a random order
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
- **Sent back:** round 2's first version slowed writing to 0.966x. Round 3's crashed on the real model after passing every check. Round 4 tried three
  layouts for large matmuls: 0.97x, 1.016x and 0.97x. Round 6's first version crashed when a tensor is multiplied by itself.
- **Close verdicts.** Chance decided rounds 5 and 7: the first timing would have sent the change back, and a second one accepted it. The five starts confirm both gains: 1.05x for
  reading and 1.09x for writing, where the loop had said 1.04x and 1.11x. The slowest start after is faster than the fastest before. The loop
  now adds starts to a close call and uses all of them.
- **One disturbed timing.** Another program was using the GPU during the first timing of round 2, and a version that made writing slower was accepted. It was
  judged again and sent back.
- **Steps outside the loop:** six, in [the log](../results/qwen.json). Three of them added checks. The rules for accepting stayed the same, and no pass was written or fixed there.
- **Right answers.** 461 of 461 checks passed per chip with the practice programs, and 455 of 455 with the held-out
  ones, each with 200 random programs. With the real weights the text is the same as plain tinygrad's in 5 of 5
  prompts, 64 tokens each.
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

**[The attention programs](EVALUATION.md#every-number)** compile to exactly the same code before and after these rounds, on both chips, so their times still hold.

## Ten more rounds

The first four aimed at the gap to llama.cpp, on the same model with random weights. They also time a prompt of 120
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
- **Round 3 had no effect at 128 tokens at once.** There, keys and state have the same shape, and the pass fell back to the older code. Round 4 solved that.
- **Steps outside the loop:** a check that round 3's agent had named, and two clearer rules in the prompt. No pass was written or fixed there.
- **Right answers.** All 1,992 checks pass, practice and held-out on both GPUs, and with the real weights the text is the
  same as plain tinygrad's in 5 of 5 prompts, at 16 and at 128 tokens at once.
- **Single attention programs** compile to the same code as before on both chips.

**Six more rounds,** mostly for right answers. Round 5's version could lose small numbers next to large ones. Rounds 6 and 7 repaired that, and 9 and 10 what
[agents that look for wrong answers](LOOP.md#agents-that-look-for-wrong-answers) found. Random weights, each timed once in its own round, so only the trend counts:

| Round | What changed | Hand-ins | Reading 1,024 tokens, per second | Minutes | Tokens: as reported | New in the agent's log |
|---|---|---|---|---|---|---|
| 5 | `two_halves`: picks a token's scale from 64 of its numbers | 2 | 4,524 | 127 | 186,759 | 719,869 |
| 6 | `two_halves`: scales by an ordinary number, not the largest | 1 | 4,427 | 33 | 105,955 | 222,072 |
| 7 | `two_halves`: scales by a small number, and keeps the second half finer | 1 | 2,787 | 18 | 127,124 | 218,938 |
| 8 | `two_halves`: numbers that don't fit get extra rounds on the matrix units | 1 | 3,171 | 133 | 290,608 | 2,408,814 |
| 9 | `two_halves`, `intel_matmul`: multiply in the program's order. `recurrent`: one crash | 1 | same code | 157 | 152,015 | 572,909 |
| 10 | `recurrent`: another crash | 1 | same code | 86 | 110,789 | 269,577 |

The minutes include waiting for the GPU.

**Held out again, after round 4.** The first 4 layers of Qwen3.5-4B, which no agent saw, with random weights and 128 tokens at once. Medians of
eight fresh starts per version in a random order ([all starts](../results/qwen-gap-4b-starts.json)). Plain tinygrad is from
[another run](../results/qwen-gap-held-out.json) with three:

| Tokens per second | Plain | Before round 1 | After round 4 | Gain from rounds 1 to 4 |
|---|---|---|---|---|
| Reading 1,024 tokens | 674 | 5,820 | 6,521 | 1.12x |
| Reading 120 tokens | 341 | 1,071 | 1,107 | 1.03x |
| Writing 32 tokens | 44 | 91 | 100 | 1.10x |

- **Not timed again after round 4.** The repairs in rounds 6 to 10 made the 0.8B model read 14% slower.
- **Starts differ.** After round 4, writing varied by 13% between starts, so the last two rows aren't exact.
- **At 32 tokens at once** reading didn't change (1.00x), and writing got 1.08x faster.
- **Three starts weren't enough.** With three, 120 tokens looked 4% slower after round 4.
- **A second model:** because of that, the loop now also times one with layers 3,072 wide, and rejects what makes it more than 3% slower.

## Prompt length and chunk size

A prompt is read in chunks. What is left after the last whole chunk goes in smaller chunks down to 16, and only the last 15 or fewer tokens
one at a time. This is the same for both versions. Medians of five fresh starts with the real weights, after the first eleven rounds. With the
six later ones, 100 tokens or more take 6 to 16% longer ([the table below](#next-to-llamacpp) has those):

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

- **Plain tinygrad** reads one token at a time by default for this model on NVIDIA. On some AMD GPUs it has hand-written
  kernels for it, which we haven't measured.

`python evaluate.py --chip nvidia --model qwen3.5-0.8b --only prompts --weights Qwen3.5-0.8B-BF16.gguf` times
these lengths and chunk sizes, and without `--weights` with random ones. Every start is in [the results](../results/nvidia-qwen3.5-0.8b.json).

GPU memory was 1.7 GB in every version, about the size of the weights.

## Next to llama.cpp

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
- **Not explained:** reading 256 tokens takes it 4.3x as long as 128.

```
python evaluate.py --chip nvidia --model qwen3.5-0.8b --only prompts --weights Qwen3.5-0.8B-BF16.gguf \
    --llama <folder with llama.cpp>
```
