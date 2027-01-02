# Design, files and sources

What the [README](../README.md) leaves out.

## Where each chip stands

| Chip | Where it stands |
|---|---|
| **GPU,** Intel and NVIDIA | The main target. The agents' passes are tuned, checked and timed here |
| **NPU,** Intel | Runs Qwen3.5-0.8B, about 0.7 s per 16 tokens with copying. Two passes from the agents |
| **CPU** | Programs compile and run after a [small setup step](SETUP.md). The tinygrad passes target GPUs and the NPU, and [a JAX pass](JAX.md) speeds up masks on the CPU |

## The Qwen rounds

**A whole model.** Eleven rounds on Qwen3.5-0.8B, which mixes softmax attention with Gated DeltaNet, on an RTX 5060 laptop
GPU. With the final passes:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/model-dark.svg">
  <img alt="Reading 1,000 tokens: 232 tokens per second in plain tinygrad, 2,741 with our passes. Writing: 45 and 96." src="../results/model-light.svg" width="600">
</picture>

The chart shows the first seven rounds:

![Tokens per second after each round, and what was sent back](../results/qwen.svg)

| Tokens per second, real weights | Plain tinygrad, 16 at once | With the passes, 128 at once | |
|---|---|---|---|
| Reading 1,024 tokens, which fills whole chunks | 236 | 3,453 | 14.7x |
| Reading 1,000 tokens | 232 | 2,741 | 11.8x |
| Reading 300 tokens | 215 | 1,672 | 7.8x |
| Reading 100 tokens | 216 | 1,349 | 6.2x |
| Reading 30 tokens | 93 | 246 | 2.6x |
| Writing 32 tokens | 45 | 96 | 2.2x |

- **How measured:** medians of five fresh starts per version, in a random order. In both, what is left of a prompt
  after the last whole chunk goes in smaller chunks down to 16, and the last 15 or fewer tokens one at a time. That is
  why short prompts gain less.
- **16 at once is plain tinygrad's best:** larger chunks don't compile in two minutes there. Its own default for this
  model on NVIDIA is one token at a time.
- **Compile time:** 58 seconds with the passes for all chunk sizes, 12 for plain tinygrad at 16.
- **Same text** as plain tinygrad after 5 of 5 test prompts, 64 tokens each. The chart is from the rounds, which use random
  weights. [Every length and chunk size](EVALUATION.md#prompt-length-and-chunk-size)
- **Held out,** random weights: on the first 4 layers of Qwen3.5-4B, reading went from 674 to 6,521 tokens per second
  and writing from 44 to 100. That was before later repairs of wrong answers, which made the 0.8B model read 14% slower. The 4B
  layers weren't timed again.

**On an Intel NPU,** two passes from the agents cut Qwen3.5-0.8B's time for 16 tokens from
278 to 162 ms, 1.72x faster than the same NPU running plain tinygrad's graph. A single token takes about the same: 6% less in the median, and more in one of three starts. On one text it
picks the same next token as tinygrad on the RTX 5060 195 times out of 200. That is the time on the chip: copying the model's
memory between steps makes it about 0.7 s per 16 tokens, and it takes a few minutes to prepare. A third pass makes
softmax attention 1.3x to 1.6x faster. A first version was withdrawn, because the NPU's own softmax loses accuracy with many
keys. [What happened](EVALUATION.md#the-rounds-on-an-intel-npu)

## A round, in detail

This is a round for tinygrad. For PyTorch and JAX, the same loop compares answers with the compiler without our passes, and speed also
with fast kernels called by hand ([PyTorch](PYTORCH.md), [JAX](JAX.md)).

1. **Report.** The loop times every kernel of the target and lists them with their share of the time, the passes that
   changed them and the code of the slowest one. If the current passes fail a check, repairing that comes first.
2. **Edit.** An agent gets the report, the passes, tinygrad's source and the lessons from earlier rounds. It can change
   anything in `passes/`. It can only run two commands: one hands in, and one shows a kernel or a crash with its
   current passes, up to 15 times.
3. **Check.** Every answer is compared with plain tinygrad's and with a 32-bit one: all attention programs, odd sizes,
   masks, overflow, infinities, NaNs, a tiny Qwen, and 40 new random programs per hand-in.
4. **Time.** Old and new passes take turns on the same GPU. A change stays if the practice programs get 1.03x faster on
   average, or the model gets 1.03x faster at reading or writing, or the passes get 10 lines shorter. Nothing may drop
   below 0.97x, and neither may a second model with other layer sizes. Repairs of wrong answers may be slower. Close calls get more fresh starts.
5. **Feedback.** If it is sent back, the agent hears why and can hand in twice more. At the end it writes a few lessons
   for the next agent.

**Round 6, as an example.** The report showed that about 60% of the reading time went to matmuls of 32-bit activations
with 16-bit weights. NVIDIA's matrix units don't take ordinary 32-bit inputs, so these ran as plain loops. The agent wrote a pass that
splits each 32-bit number into two 16-bit ones, the rounded value and the remainder, runs both through the matrix units
and accumulates in 32 bits. The first hand-in crashed on a check where a tensor is multiplied by itself. The second
passed all 257 checks and made reading 1.24x faster in the final timing. It also made chunks of 16 and 32 tokens slower,
which the loop didn't measure then and does now.

The agent is only used to improve the passes. Compiling a program runs no agent and no search.

## Running without anyone watching

It also runs from the command line, without anyone watching. That way has only been tested with a scripted agent:

```
python build.py --improve --agent "<command>" --chip nvidia --rounds 4      # add --model qwen3.5-0.8b to work on the model
```

**Run the tests:** `python -m pytest tests`, with `DEV=CL` or `DEV=CUDA` to include the GPU tests. [More on setup and the
loop](SETUP.md)

## The compiler

tinygrad lowers Python tensor code to GPU kernels in stages. The passes, in blue, hook in between them. There
are 16, and three are only for the NPU:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    A[Attention in Python] -- "graph of the whole computation" --> P1["<b>Rewrite the graph</b><br/>one_kernel, skip_masked, even_sizes,<br/>shared_heads, recurrent, one_token,<br/>small_changes, whole_steps,<br/>softmax_trips (NPU)"]
    P1 -- "kernels, as loops" --> P2["<b>Divide the loops across the GPU</b><br/>growing_length, two_halves, share_reads,<br/>neighbours, intel_matmul, growing_table"]
    P2 -- "low-level code" --> P3["<b>Change how memory is read</b><br/>block_reads"]
    P3 --> O["GPU code: OpenCL for Intel, PTX for NVIDIA"]
    classDef ours fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    class P1,P2,P3 ours
```

[What each pass does](PASSES.md)

**Design choices**
- **Agents edit the compiler, not kernels.** One pass applies to every program it matches. The passes from the Qwen
  rounds also make five held-out recurrent programs 1.3x to 3.4x faster than plain tinygrad.
- **Tests, not proofs.** That lets an agent write arbitrary rewrites in Python, but a wrong pass can still slip through.
- **Fresh starts.** The same code can run several percent faster or slower each time a program starts, so a single start
  can't settle a small gain.
- **Bigger kernels cost compile time.** A chunk of 128 tokens takes about 21 seconds to compile with the passes, and all
  chunk sizes together 57 to 59.

| | |
|---|---|
| [loop.py](../loop.py), [improve.py](../improve.py) | The agent loop, and one round of it |
| [look.py](../look.py) | Shows an agent one kernel or crash |
| [ask.py](../ask.py) | Optional: lets an agent ask if an idea is always right. Used in one round |
| [passes/](../passes), [history/](../history) | The passes, now and after each accepted round |
| [compiler.py](../compiler.py) | Hooks the passes into tinygrad |
| [checks.py](../checks.py), [measure.py](../measure.py) | Correctness and timing |
| [npu.py](../npu.py), [npu_lm.py](../npu_lm.py) | Optional: the same programs, and a language model, on an Intel NPU |
| [programs.py](../programs.py), [models.py](../models.py) | Practice programs and whole models |
| [pytorch/](../pytorch) | The same parts for PyTorch: [four passes](PYTORCH.md), their checks and their timing. The same agent loop runs on it |
| [xla/](../xla) | The same parts for JAX: [two passes](JAX.md), their checks and their timing. The same agent loop runs on it |
| [compilers.py](../compilers.py), [judging.py](../judging.py), [parts.py](../parts.py) | What the compilers share |
| [held_out.py](../held_out.py), [evaluate.py](../evaluate.py) | Programs agents never get, and the final tests |

## Related work

[KCert](https://arxiv.org/abs/2612.18795) is among the closest: its agents also write reusable compiler passes, for many more
kernels and with proofs. [KernelAgent](https://github.com/meta-pytorch/KernelAgent) and
[TLX Agent](https://facebookexperimental.github.io/triton/website/tlx-agent.html) use agents to optimize individual
kernels. [Comparison and more](PASSES.md#how-it-compares)

## Built on

| Source | What we use from it |
|---|---|
| [tinygrad](https://github.com/tinygrad/tinygrad) | The compiler. The passes plug into it, and it does everything else |
| [Flash Attention](https://arxiv.org/abs/2205.14135), Dao et al., NeurIPS 2022 | The idea behind `one_kernel`: don't store the scores |
| [Gated Delta Networks](https://arxiv.org/abs/2412.06464), Yang et al., ICLR 2025 | The memory update in the recurrent programs, which Qwen3.5 also uses |
| [Rigorous Benchmarking in Reasonable Time](https://doi.org/10.1145/2464157.2464160), Kalibera and Jones, ISMM 2013 | Repeating fresh starts, not only runs within one start |
| [Scientific Benchmarking of Parallel Computing Systems](https://doi.org/10.1145/2807591.2807644), Hoefler and Belli, SC 2015 | Medians and a random order of versions. They advise averaging times over ratios. We still average speedups, with the geometric mean, because the slowest programs would hide the rest, and [list every program](EVALUATION.md) too |
| [Producing Wrong Data Without Doing Anything Obviously Wrong](https://doi.org/10.1145/1508244.1508275), Mytkowicz et al., ASPLOS 2009 | Not trusting a small gain measured in a single setup |
| [KCert](https://arxiv.org/abs/2612.18795), Venkatesh et al., 2026, preprint | Testing accepted passes on programs the agents never see |
