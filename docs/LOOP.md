# What the runs show about the loop

Back to the [README](../README.md). This page is about the system: what agents could do in it, what the checks missed, and what was changed
because of that. How the loop works is in [DESIGN.md](DESIGN.md#a-round-in-detail), and the speed of the passes in [EVALUATION.md](EVALUATION.md).

Each run was started with one question. Every round ran once, with Claude Code, so a run shows what can happen and not how often.

## In numbers

The 37 rounds with a full log in [results/](../results) made 65 hand-ins. The first four rounds ([a shorter log](../results/long-run.json)) aren't counted.
31 hand-ins were accepted, one in each of 31 rounds, and 34 were sent back:

| Why a hand-in was sent back | How often |
|---|---|
| A wrong answer in the checks | 18 |
| A timed program got more than 3% slower | 8 |
| Too little gain | 7 |
| The model crashed | 1 |

**Steps outside the loop** are fixes and decisions that no agent in the loop made, such as a new check. Claude Code made them, under Ritik's
direction. Most logs list them as `human_steps`. Passes that were repaired this way are marked in [the table of faults](#faults-in-accepted-passes).

## Main results

- **The same loop works for three compilers.** It was built for tinygrad. In PyTorch and JAX, its first rounds also ended with an accepted pass.
- **Agents fix what the loop measures.** Our passes made programs with a KV cache up to 7.6 times slower, and no round noticed while those programs weren't
  timed. After four of them were added, one round removed the slowdown.
- **Passing every check isn't proof.** Several accepted passes had faults in cases that no check covered. [The table below](#faults-in-accepted-passes)
  lists them.
- **An agent that only looks for wrong answers finds such cases.** In its first two trials, it found a real fault with its first try each time.
- **Repairs reach as far as their checks.** One repair fixed the example in the check and not its variations. New checks now come with variations.
- **Small gains need many starts.** With three starts, reading 120 tokens with a model that no agent saw looked 4% slower. With eight, it was 3% faster.
- **A pass can quietly do nothing.** One agent saw from a speedup of exactly 1.000x that its new code hadn't run. The next agent finished it.
- **Waiting can cost more tokens than working.** In one round, about 1.8 of 2.0 million new tokens were the agent's own conversation, loaded again after
  each long wait.

## The runs

### NVIDIA: the gap to llama.cpp

- **Question:** what does the loop do with a gap that no single kernel explains?
- **Result:** ten rounds, all accepted. The first five and the eighth made Qwen3.5-0.8B faster, and the other four repaired wrong answers
  ([times](QWEN.md#ten-more-rounds)).
- **Limit:** the repairs cost speed. Reading 1,024 tokens went from 4,524 tokens per second after round 5 to 3,171 after round 8.

### Intel: the KV cache

- **Question:** one of our passes helps some programs and slows down others. Can an agent remove the slowdown and keep the gain?
- **Result:** yes, in one round. The slow step was a safety check over the whole table, and the agent limited it to programs where it can pay off. It also
  added a pass for partly filled tables ([times](EVALUATION.md#a-round-for-the-kv-cache)).
- **Would the loop catch such a slowdown now?** We gave it the older passes without and with `skip_masked`, as if that were a new change. Causal attention
  got 1.62x faster and a sliding window 2.80x, but 8 new tokens ran at 0.40x (grouped heads) and 0.16x (separate heads). It would be sent back.

### NPU: softmax, with questions

- **Question:** does an agent ask whether an idea is right, if the prompt says that it can? And does it act on the answer?
- **Result:** it asked four times, and changed its pass twice because of the answers. The final version was accepted.
- **Limit:** the answers came from simulated 16-bit numbers, and were stricter than the chip. Too large results become infinity there, and the NPU
  stops at 65,504. Neither of the two examples that led to a change went wrong on the chip itself.
- **Help from us:** the prompt's example had two measured facts about the chip: how exact its `exp` is, and below which size a number becomes 0. The
  second was too broad, because a single `*`, `+` or `-` keeps small numbers.

### PyTorch: sigmoid attention

- **Question:** does the loop work on a compiler that it wasn't built for, and can an agent add a kernel of its own there?
- **Result:** yes. `torch.compile` ran three kernels: one wrote every score to memory (0.51 ms), one did the sigmoid and the mask (0.36 ms), and one multiplied
  with `v` (0.28 ms). The agent's pass does all of it in one. It was accepted with the third hand-in, and is 1.8x to 2.8x faster on the three practice
  programs than the best that was timed then, without `max-autotune` ([the log](../results/pytorch-sigmoid.json), [all rivals](PYTORCH.md#speed)).
- **Cost:** 2.0 million new tokens, over the limit of 1.5 million. The agent reported 184,783.

### PyTorch: vision transformers

- **Question:** is anything left for a pass when NVIDIA's library does 86% of the work?
- **Result:** yes, around the library. Twelve tile shapes for the multiply itself were no faster. Saving padding, and trips to memory for the bias and the GELU, made
  whole models 1.08x to 1.29x faster than PyTorch's best without `max-autotune` ([the log](../results/pytorch-vision.json), [all rivals](PYTORCH.md#speed)).
- **Sent back once:** the first hand-in left out a rounding step. It was a bit more exact on average, but small models with random weights are so
  sensitive that some answers moved far away. The agent showed this on 60 random models.
- **Cost:** 539,343 new tokens of a limit of 1 million.

### JAX: a sliding window

- **Question:** can an agent close the gap to NVIDIA's own kernel in a compiler that can only be changed from the outside?
- **Result:** mostly, and with that kernel. A sliding window was 15 times slower than cuDNN called by hand. The agent's pass finds attention in ordinary code and
  calls cuDNN. The practice programs got 1.65x faster on average, and reach 0.96x of JAX at its best ([times](JAX.md#speed)). One program
  of them got 10.3x faster, and the other attention programs 1.4x to 1.9x. XLA had a pass like it until 2025.
- **Help from us:** the prompt says that a pass may call the libraries that JAX calls, and the fastest versions by hand were in the agent's folder.
- **Limit of its log:** [it](../results/jax-round.json) says 3.1x, because XLA's tuning was off while the loop timed. The times above are from a new timing
  with tuning on, in three starts.
- **Cost:** 350,004 new tokens of a limit of 1 million. The agent reported 162,860.

## Agents that look for wrong answers

[breaker.py](../breaker.py) gives an agent one pass and its checks, and asks for a program that the pass gets wrong. In the first two trials:

| Pass | Known fault? | Tries | Real faults |
|---|---|---|---|
| `two_halves` | Yes, one, and the agent wasn't told | 3 | 2: the known one, and an overflow |
| `recurrent` | No | 5 | 2 crashes of the compiler |

- **Effort:** they read the code for 1.5 and 4.8 minutes before the first try. About 500 checks per chip had missed these faults.
- **What counts as a fault:** the answer is wrong with the pass and right without it. An error doesn't count if moving the inputs by one unit of rounding changes the
  answer about as much.
- **What they read:** by their transcripts, only their folder, tinygrad's source and the output of their own commands.
- **Help from us:** we picked the pass. So this tests finding a fault in a given pass, not finding out which pass has one.
- **For PyTorch and JAX,** one agent read the code of accepted passes, and a second one attacked the repairs. Later, an agent listed what each of three
  PyTorch passes relies on, and another wrote a program against each point. More than half of those 30 programs got a wrong answer or an error.

## Faults in accepted passes

Each of these passed every check at the time. All are repaired and have a check or a test now, except where the table says otherwise.
"Directly" means by Claude Code outside the loop:

| Pass | Fault | Found by | Repaired |
|---|---|---|---|
| `one_kernel` | Crash with a mask of which a part was overwritten | tests | directly |
| `one_kernel` | Crash with a mask that was saved in memory and then overwritten | new checks | directly |
| `one_kernel` | Slow with masks read from memory | the agent that wrote it | directly |
| `skip_masked` | Crash when a mask hides the whole first block | new checks | directly |
| `skip_masked` | Up to 7.6 times slower with a few new tokens in a KV cache | timing new programs | in the loop |
| `even_sizes` | Crash with sizes that are only known while the program runs | new checks | in the loop |
| `shared_heads` | Crash when such a kernel is launched, in three programs | new checks | in the loop |
| `native_softmax` | 1.2% off with 2,048 keys, because the NPU's softmax drops small weights. Withdrawn | held-out programs | withdrawn |
| `native_softmax`, `small_changes` | A wrong answer with infinite inputs on the NPU | a random program | in the loop |
| `softmax_trips` | One head with an added mask didn't compile | a random program | in the loop |
| `two_halves` | Lost small numbers next to large ones that the weights skip | reading the code | in the loop |
| `two_halves`, `intel_matmul` | Overflow in a product of three factors, from a changed order | an attacking agent, then new checks | in the loop |
| `two_halves` | Less exact when very large numbers cancel out. [A limit](PASSES.md#the-passes), not repaired | [agentic-compute-proofs](https://github.com/WarpRomo/agentic-compute-proofs) | no |
| `recurrent` | Two crashes, when a place in memory is read both before and after it's overwritten | an attacking agent | in the loop |
| `skip_hidden` | A number in place of NaN when every key that a token sees is infinite | a random program | directly |
| `skip_hidden` | NaN with an infinite key, in 32-bit causal attention | a random program | directly |
| `fuse_linear`, `trim_attention` | Crash in a `.view()` right after attention, a scale of 0 read as no scale, and one rounding too many with `nn.Linear` | reading the code, then new checks | directly |
| Four PyTorch and JAX passes | Eight faults: a mask as an input, a bias of one number, writing through `out=` or `inplace=True`, and autocast | an agent reading the code | directly |
| `skip_hidden`, `fuse_linear`, `trim_attention`, `fuse_sigmoid` | Changes in place, autocast, over 65,535 heads, and tensors with over 2^31 numbers, where a kernel could read outside its memory. [These cases are now left to PyTorch](PYTORCH.md#what-the-passes-support). One is open: many infinite keys under a causal mask | attacking agents | directly |
| `cudnn_attention` | No NaN where a softmax written by hand overflows | a random program | directly |
| `cudnn_attention` | Its import failed outside the loop's folder | using it as a user does | directly |

**What they have in common:** the checks varied sizes and numbers, and hardly varied how a program is written.

## What was changed in the loop

| Gap | Now |
|---|---|
| A program that couldn't be checked, for example with a full memory, was skipped | It runs again alone. If it still can't run, the hand-in waits. Every result names what was skipped |
| Random programs hardly varied how code is written | Each fault has a check with variations. Random programs still vary mostly sizes and numbers. In PyTorch, every step is tried on tensors without numbers, so that PyTorch itself says what it writes to |
| A repair was compared with the speed of the wrong version | It's compared with the same code without passes |
| A failed check was blamed on the new change, also if the older passes fail it | The older passes are tried too, and the agent hears the result and gets one more hand-in |
| Programs that plain tinygrad can't run counted against a pass. One correct hand-in was sent back for that, and is among the 18 above | They are left out and named |
| On the NPU, a program that could be translated only without the passes was skipped. That hid 44 programs | It counts as wrong |
| The exact answer wasn't always exact: in 32 bits like the program, or not rounded to 16 | On NVIDIA, very large 32-bit cases are compared in 64 bits. In PyTorch, the exact answer is rounded to the program's type |
| Programs with a cache, short prompts and a second model weren't timed | Cache programs are timed in every round whose passes change their code. Short prompts and a second model are timed in rounds on a model |
| A close verdict rested on one timing | It gets more fresh starts, and all of them count |
| Unchanged code was timed, up to 31 starts | The code is compared first |
| Other work on the chip disturbed timings. One program compiling on another core made writing 8% slower, and running checks 23% | The loop waits for a quiet GPU and holds it while it judges, on NVIDIA. It doesn't look at the load on the processor |
| XLA's tuning was off while timing | Only the checks run without it |
| Tokens were counted as the agent reports them | The agent's log counts, and the loop stops it at the limit |
| A hand-in that waits for the chip looked stuck | It says every few minutes that it's waiting |

## Limits

- **One coding agent and one laptop.** No other agent was tried in a real round.
- **One run per question.** So there is no success rate.
- **The checks and the passes share a process.** So every accepted change is also read for code that recognises a check or a program.
- **We chose the targets and wrote the programs,** except for Qwen3.5-0.8B.
