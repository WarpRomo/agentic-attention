# agentic-attention

An agentic system that improves an ML compiler for attention. A coding agent writes compiler passes, and correctness
checks and timing on the real chip decide which ones stay. It is built on [tinygrad](https://github.com/tinygrad/tinygrad).

One of three connected projects. [agentic-kernels](https://github.com/WarpRomo/agentic-kernels) is an agentic system that
writes and tunes kernels across chips, and [agentic-compute-proofs](https://github.com/WarpRomo/agentic-compute-proofs)
checks and proves optimizations in Lean.

| Chip | Where it stands |
|---|---|
| **GPU,** Intel and NVIDIA | The main target. The agents' passes are tuned, checked and timed here |
| **NPU,** Intel | Optional and early. Qwen3.5-0.8B runs, but slowly. Two passes from the agents |
| **CPU** | Tried only: programs compile and run after a [small setup step](docs/SETUP.md), but no pass helps yet |

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    A[Attention in Python] --> B["Compiler<br/>tinygrad + our passes"]
    B --> C[GPU code]
    B -- "report on the slowest kernel" --> D[AI agent]
    D -- "edited passes" --> E["Tests and timing"]
    E -- "rejected, with the reason" --> D
    E -- "accepted: passes saved" --> B
    classDef ours fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    class D ours
```

## Results

**A whole model.** Eleven rounds on Qwen3.5-0.8B, which mixes softmax attention with Gated DeltaNet, on an RTX 5060 laptop
GPU. The chart shows the first seven:

![Tokens per second after each round, and what was sent back](results/qwen.svg)

The table compares with plain tinygrad. **llama.cpp is still clearly faster** on the same GPU and weights file: 3.6x at
reading 1,000 tokens, 7.2x at 100 and 1.6x at writing. [The comparison, and where our time goes](docs/EVALUATION.md#next-to-llamacpp)

| Tokens per second, real weights | Plain tinygrad, 16 at once | With the passes, 128 at once | |
|---|---|---|---|
| Reading 1,024 tokens, which fills whole chunks | 231 | 4,045 | 17.5x |
| Reading 1,000 tokens | 228 | 3,080 | 13.5x |
| Reading 300 tokens | 208 | 1,745 | 8.4x |
| Reading 100 tokens | 213 | 1,450 | 6.8x |
| Reading 30 tokens | 91 | 253 | 2.8x |
| Writing 32 tokens | 44 | 101 | 2.3x |

- **How measured:** medians of five fresh starts per version, in a random order. In both, what is left of a prompt
  after the last whole chunk goes in smaller chunks down to 16, and the last 15 or fewer tokens one at a time. That is
  why short prompts gain less.
- **16 at once is plain tinygrad's best:** larger chunks don't compile in two minutes there. Its own default for this
  model on NVIDIA is one token at a time.
- **Compile time:** 42 seconds with the passes for all chunk sizes, 12 for plain tinygrad at 16.
- **Same text** as plain tinygrad after 5 of 5 test prompts, 64 tokens each. The chart is from the rounds, which use random
  weights. [Every length and chunk size](docs/EVALUATION.md#prompt-length-and-chunk-size)
- **Held out,** random weights: on the first 4 layers of Qwen3.5-4B, reading went from 674 to 6,521 tokens per second
  and writing from 44 to 100.

**Single attention programs.** Average speedup (geometric mean) on 9 programs that no agent worked on, 4 new attention
types and 5 new sizes:

| Compared with | Intel GPU | NVIDIA GPU |
|---|---|---|
| tinygrad | 2.34x | 2.09x |
| PyTorch | 1.30x | 0.97x |

On NVIDIA, PyTorch is faster on 6 of the 9. These are medians of ten starts on the GPU built into a Core Ultra 7 255HX
and on the RTX 5060. [Every number, and how it was measured](docs/EVALUATION.md)

**On an Intel NPU,** which is optional and early, two passes from the agents cut Qwen3.5-0.8B's time for 16 tokens from
278 to 162 ms, 1.72x faster than the same NPU running plain tinygrad's graph. A single token gains about 6%. On one text it
picks the same next token as tinygrad on the RTX 5060 195 times out of 200. That is the time on the chip: copying the model's
memory between steps makes it about 0.7 s per 16 tokens, and it takes a few minutes to prepare. Another pass made softmax
attention 1.9x faster and was withdrawn, because the NPU's own softmax loses accuracy with many keys. [What
happened](docs/EVALUATION.md#the-rounds-on-an-intel-npu)

## How a round works

1. **Report.** The loop times every kernel of the target and lists them with their share of the time, the passes that
   changed them and the code of the slowest one. If the current passes fail a check, repairing that comes first.
2. **Edit.** An agent gets the report, the passes, tinygrad's source and the lessons from earlier rounds. It can change
   anything in `passes/`. It can only run two commands: one hands in, and one shows a kernel or a crash with its
   current passes, up to 15 times.
3. **Check.** Every answer is compared with plain tinygrad's and with a 32-bit one: all attention programs, odd sizes,
   masks, overflow, infinities, NaNs, a tiny Qwen, and 40 new random programs per hand-in.
4. **Time.** Old and new passes take turns on the same GPU. A change stays if the practice programs get 1.03x faster on
   average, or the model gets 1.03x faster at reading or writing, or the passes get 10 lines shorter. Nothing may drop
   below 0.97x, and neither may a second model with other layer sizes. Close calls get more fresh starts.
5. **Feedback.** If it is sent back, the agent hears why and can hand in twice more. At the end it writes a few lessons
   for the next agent.

**Round 6, as an example.** The report showed that about 60% of the reading time went to matmuls of 32-bit activations
with 16-bit weights. NVIDIA's matrix units only take 16-bit inputs, so these ran as plain loops. The agent wrote a pass that
splits each 32-bit number into two 16-bit ones, the rounded value and the remainder, runs both through the matrix units
and accumulates in 32 bits. The first hand-in crashed on a check where a tensor is multiplied by itself. The second
passed all 257 checks and made reading 1.24x faster in the final timing. It also made chunks of 16 and 32 tokens slower,
which the loop didn't measure then and does now.

The agent is only used to improve the passes. Compiling a program runs no agent and no search.

The loop changes too. [What each run taught us about it](docs/LOOP.md) lists what went wrong and what we changed.

## Two ideas from the agents

Every idea, kept or not, is in the [idea log](docs/IDEAS.md). The pictures are simplified, and the times are for one
attention program just before and after the pass was added.

**Lanes share a row.** GPU threads, or lanes, run in teams of 16 (Intel) or 32 (NVIDIA). tinygrad gave each lane its own
row to reduce, so a team read from as many distant places. Two agents, one per GPU, unrolled the loop along the row
instead, so neighbouring lanes read neighbouring numbers. Shown: attention with 64 small heads on the Intel GPU.

![Lanes reading separate rows, then sharing one row](results/idea-neighbours.svg)

**Never store the scores.** An agent fused softmax attention into a single kernel that uses each block of scores right
away and never writes it to memory. This is the idea behind [Flash Attention](https://arxiv.org/abs/2205.14135). Shown:
causal attention on NVIDIA.

![All scores stored, then one block at a time](results/idea-one-kernel.svg)

## Run it

It needs Linux or WSL, Python 3.12, and an Intel or NVIDIA GPU. Intel GPUs also need an
[OpenCL driver](docs/SETUP.md).

```
git clone https://github.com/WarpRomo/agentic-attention
cd agentic-attention
pip install -r requirements.txt
```

**Compile an attention program** and see the time of each kernel. The GPU code goes in `out/`:

```
python build.py causal --chip nvidia     # or --chip intel
python build.py examples/my_attention.py:prefix --chip intel --shapes 1x16x1024x64 1x16x1024x64 1x16x1024x64
```

**Improve the passes** from inside your coding agent: open the repo in Claude Code and ask it to improve the passes. It
follows [these instructions](.claude/skills/improve-passes/SKILL.md) and starts a new subagent for each round. Any agent
that can start subagents could follow them, but Claude Code is the only one used so far. A round took 150k to 340k tokens
as Claude Code reports them, and 280k to 1.35M new tokens by the agents' own logs.

It also runs from the command line, without anyone watching. That way has only been tested with a scripted agent:

```
python build.py --improve --chip nvidia --rounds 4      # add --model qwen3.5-0.8b to work on the model
```

**Run the tests:** `python -m pytest tests`, with `DEV=CL` or `DEV=CUDA` to include the GPU tests. [More on setup and the
loop](docs/SETUP.md)

## The compiler

tinygrad lowers Python tensor code to GPU kernels in stages. The passes, in blue, hook in between them. There
are 14, and two are only for the NPU:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    A[Attention in Python] -- "graph of the whole computation" --> P1["<b>Rewrite the graph</b><br/>one_kernel, skip_masked, even_sizes,<br/>shared_heads, recurrent, one_token,<br/>small_changes, whole_steps (NPU)"]
    P1 -- "kernels, as loops" --> P2["<b>Divide the loops across the GPU</b><br/>growing_length, two_halves, share_reads,<br/>neighbours, intel_matmul"]
    P2 -- "low-level code" --> P3["<b>Change how memory is read</b><br/>block_reads"]
    P3 --> O["GPU code: OpenCL for Intel, PTX for NVIDIA"]
    classDef ours fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    class P1,P2,P3 ours
```

[What each pass does](docs/PASSES.md)

**Design choices**
- **Agents edit the compiler, not kernels.** One pass applies to every program it matches. The passes from the Qwen
  rounds also make five held-out recurrent programs 1.3x to 3.4x faster than plain tinygrad.
- **Tests, not proofs.** That lets an agent write arbitrary rewrites in Python, but a wrong pass can still slip through.
- **Fresh starts.** The same code can run several percent faster or slower each time a program starts, so a single start
  can't settle a small gain.
- **Bigger kernels cost compile time.** A chunk of 128 tokens takes about 21 seconds to compile with the passes, and all
  chunk sizes together 48.

| | |
|---|---|
| [loop.py](loop.py), [improve.py](improve.py) | The agent loop, and one round of it |
| [look.py](look.py) | Shows an agent one kernel or crash |
| [ask.py](ask.py) | Optional: lets an agent ask if an idea is always right. Not used in a round yet |
| [passes/](passes), [history/](history) | The passes, now and after each accepted round |
| [compiler.py](compiler.py) | Hooks the passes into tinygrad |
| [checks.py](checks.py), [measure.py](measure.py) | Correctness and timing |
| [npu.py](npu.py), [npu_lm.py](npu_lm.py) | Optional and early: the same programs, and a language model, on an Intel NPU |
| [programs.py](programs.py), [models.py](models.py) | Practice programs and whole models |
| [held_out.py](held_out.py), [evaluate.py](evaluate.py) | Programs agents never get, and the final tests |

## Limitations

- **Known faults,** all with very unusual numbers or programs. [two_halves](docs/PASSES.md#the-passes) on NVIDIA can silently give
  wrong answers next to numbers over a billion times larger that the weights skip. There, and in `intel_matmul` on Intel, a product of
  three factors can overflow halfway and give NaN. On NVIDIA, `recurrent` can crash a program. Repairs are underway, and
  [PASSES.md](docs/PASSES.md#the-passes) says how to avoid each.
- **Slower with a KV cache on the Intel GPU:** when several new tokens join a cache of about 4,100, the passes make a step 1.7 to 9
  times slower than plain tinygrad. [Deleting one pass avoids most of it](docs/PASSES.md#slower-with-a-kv-cache).
- On NVIDIA, PyTorch is faster on most attention programs. Only two laptop GPUs were tested.
- The passes are tested, not proven correct.
- The model speeds are for one model family, on one GPU.
- The five passes from the Qwen rounds are for NVIDIA only. A new kind of GPU needs its own passes.

## Related work

[KCert](https://arxiv.org/abs/2612.18795) is the closest: its agents also write reusable compiler passes, for many more
kernels and with proofs. [KernelAgent](https://github.com/meta-pytorch/KernelAgent) and
[TLX Agent](https://facebookexperimental.github.io/triton/website/tlx-agent.html) use agents to optimize individual
kernels. [Comparison and more](docs/PASSES.md#how-it-compares)

## Built on

| Source | What we use from it |
|---|---|
| [tinygrad](https://github.com/tinygrad/tinygrad) | The compiler. The passes plug into it, and it does everything else |
| [Flash Attention](https://arxiv.org/abs/2205.14135), Dao et al., NeurIPS 2022 | The idea behind `one_kernel`: don't store the scores |
| [Gated Delta Networks](https://arxiv.org/abs/2412.06464), Yang et al., ICLR 2025 | The memory update in the recurrent programs, which Qwen3.5 also uses |
| [Rigorous Benchmarking in Reasonable Time](https://doi.org/10.1145/2464157.2464160), Kalibera and Jones, ISMM 2013 | Repeating fresh starts, not only runs within one start |
| [Scientific Benchmarking of Parallel Computing Systems](https://doi.org/10.1145/2807591.2807644), Hoefler and Belli, SC 2015 | Medians and a random order of versions. They advise averaging times over ratios. We still average speedups, with the geometric mean, because the slowest programs would hide the rest, and [list every program](docs/EVALUATION.md) too |
| [Producing Wrong Data Without Doing Anything Obviously Wrong](https://doi.org/10.1145/1508244.1508275), Mytkowicz et al., ASPLOS 2009 | Not trusting a small gain measured in a single setup |
| [KCert](https://arxiv.org/abs/2612.18795), Venkatesh et al., 2026, preprint | Testing accepted passes on programs the agents never see |

## License

Apache 2.0. The code was written with Claude Code.
