# agentic-attention

An agentic system that improves an ML compiler for attention. Your coding agent writes the compiler passes, and checks
and timing on a real GPU decide what stays. It is built on [tinygrad](https://github.com/tinygrad/tinygrad) and tested on
Intel and NVIDIA GPUs.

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

## How it works

A compiler pass is a step that rewrites a program to make it faster. In each round:

1. **The loop picks a target.** It times each kernel and writes a report on what is slow. If the current passes fail a
   check, fixing that comes first.
2. **An agent edits the passes.** It gets the report, the passes and the lessons from earlier rounds.
3. **The loop checks and times them.** Every change has to pass [over 200 checks](docs/EVALUATION.md#how-it-was-tested)
   per GPU, with odd sizes, overflows, infinities, NaNs and new random programs each time.
4. **It keeps the change or sends it back.** A change stays if the programs get at least 3% faster on average, or the
   passes get shorter, and no program slows down by more than 3%. A repair doesn't need a gain. When a change is sent
   back, the agent gets the reason and can try again.

The agent is only used to improve the passes. Normal compilation doesn't run an agent or a search.

## Run it with your own coding agent

Requires Linux or WSL, Python 3.12, and an Intel or NVIDIA GPU. Intel GPUs also need an
[OpenCL driver](docs/SETUP.md).

```
pip install -r requirements.txt
```

Open the repo in Claude Code and ask it to improve the passes. It follows
[these instructions](.claude/skills/improve-passes/SKILL.md) and starts a new subagent for each round. Other coding
agents can follow the same file, but only Claude Code has been used so far.

You can also run it from the command line, without anyone watching:

```
python build.py --improve --chip nvidia --rounds 4
```

Both use up tokens of your plan. [More on the loop](docs/SETUP.md)

## Results

Average speedup on 9 attention programs that the agents did not work on (4 new attention types, 5 new sizes):

| Compared with | Intel | NVIDIA |
|---|---|---|
| tinygrad | 2.34x | 2.02x |
| PyTorch | 1.30x | 0.93x |

PyTorch is faster on 6 of the 9 programs on NVIDIA. The numbers are medians of ten runs on two laptop GPUs: the one
built into a Core Ultra 7 255HX, and an RTX 5060. In an earlier run, the two passes we started from gave 1.23x over
tinygrad on Intel and 1.00x on NVIDIA.

![Speedup over tinygrad for each program](results/speed.svg)

[All results and how they were measured](docs/EVALUATION.md)

## Ideas from the agents

Four examples. The pictures are simplified, and the times are for a whole attention program just before and after the
idea was added.

**1. Read memory side by side.** A GPU runs its threads, called lanes, in teams of 16 (Intel) or 32 (NVIDIA). tinygrad
gave each lane its own row to add up, so they all read from different places. Two agents, one per GPU, made the lanes share
a row instead. Shown: attention with 64 small heads on Intel.

![Lanes reading separate rows, then sharing one row](results/idea-neighbours.svg)

**2. Never store the scores.** Attention computes a score for every pair of tokens. An agent wrote a single kernel that
uses each block of scores right away and throws it out. This is the idea behind
[Flash Attention](https://arxiv.org/abs/2205.14135). Shown: causal attention on NVIDIA.

![All scores stored, then one block at a time](results/idea-one-kernel.svg)

**3. Skip what the mask hides.** With a sliding window, each token only looks at the last 256, but every score was still
computed. An agent used the mask's formula to find blocks that are fully hidden, and skips them. Shown: sliding-window
attention on Intel.

![All scores computed, then only blocks near the diagonal](results/idea-skip-masked.svg)

**4. Pad awkward sizes.** The fast matrix instructions work on blocks of 16. With 1,000 tokens the blocks don't fit, so
tinygrad used slow loops. An agent padded the inputs to fit, and hid the extra tokens so that the answer stays the
same. Shown: causal attention with 1,000 tokens on NVIDIA.

![A size that doesn't fit blocks, then padded to fit](results/idea-even-sizes.svg)

The passes have been merged and trimmed since. [All 7 passes](docs/PASSES.md)

## The compiler

tinygrad turns Python tensor code into GPU kernels in stages. This project adds 7 passes, which are steps
that rewrite the program between those stages. The passes are in blue, and the arrows show what tinygrad produces at
each stage:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    A[Attention in Python] -- "graph of the whole computation" --> P1["<b>Rewrite the graph</b><br/>one_kernel, skip_masked, even_sizes, shared_heads"]
    P1 -- "kernels, as loops" --> P2["<b>Divide the loops across the GPU</b><br/>neighbours, intel_matmul"]
    P2 -- "low-level code" --> P3["<b>Change how memory is read</b><br/>block_reads"]
    P3 --> O["GPU code: OpenCL for Intel, PTX for NVIDIA"]
    classDef ours fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    class P1,P2,P3 ours
```

Some passes are only for one of the two GPUs. [What each pass does](docs/PASSES.md)

To compile an attention program and see the time of each kernel:

```
python build.py causal --chip nvidia     # or --chip intel
```

The GPU code goes in `out/`. For your own attention function, give its file, its name and its input shapes:

```
python build.py examples/my_attention.py:prefix --chip intel --shapes 1x16x1024x64 1x16x1024x64 1x16x1024x64
```

To run the tests:

```
python -m pytest tests                   # set DEV=CL or DEV=CUDA to include the GPU tests
```

## Code

| | |
|---|---|
| [loop.py](loop.py) | The agent loop: picks targets, starts agents, keeps score |
| [improve.py](improve.py) | One round: the report, accepting or rejecting changes |
| [passes/](passes) | The 7 passes ([what each one does](docs/PASSES.md)) |
| [compiler.py](compiler.py) | Connects the passes to tinygrad |
| [checks.py](checks.py) | The correctness checks that every change has to pass |
| [measure.py](measure.py) | Timing, for whole programs and single kernels |
| [programs.py](programs.py), [held_out.py](held_out.py) | The attention programs used for development and for the final test |
| [models.py](models.py) | Whole language models as targets, with random weights |
| [history/](history) | The passes after each round |

## Limitations

- Only attention, and only tested on the two GPUs above.
- A new GPU needs passes that suit it. The agent loop is meant to write those, as it did for Intel and NVIDIA, but it
  hasn't been tried on a third GPU. tinygrad has to support the GPU, and it takes
  [a few lines to connect it](docs/SETUP.md).
- The passes are tested, not proven correct.
- When a size is only known while the program runs, as in many language models, `one_kernel` and `even_sizes` don't
  apply yet.
- On a GPT-2-sized model with random weights, the speedup over tinygrad is 3.1x on Intel and
  1.2x on NVIDIA.

## Related work

[KernelAgent](https://github.com/meta-pytorch/KernelAgent) and
[TLX Agent](https://facebookexperimental.github.io/triton/website/tlx-agent.html) use agents to optimize individual
kernels. Here the agent changes the compiler, so an improvement applies to every program it matches.
[KCert](https://arxiv.org/abs/2612.18795) also has agents write compiler passes, for many more kernels and with proofs.
[Full comparison](docs/PASSES.md#how-it-compares)

## License

Apache 2.0. The code was written with Claude Code.
