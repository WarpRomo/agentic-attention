# agentic-attention

An agentic system for improving ML compilers, focused on attention, the core step of most language models. AI agents write compiler
passes, which are steps that rewrite a program to run faster. Checks and timing on the real chip decide which ones stay. It works on GPUs
and an NPU, and programs also run on CPUs. The passes plug into [tinygrad](https://github.com/tinygrad/tinygrad),
[PyTorch](docs/PYTORCH.md) and [JAX](docs/JAX.md).

One of three connected projects. [agentic-kernels](https://github.com/WarpRomo/agentic-kernels) is an agentic system for writing and tuning
kernels across chips, and [agentic-compute-proofs](https://github.com/WarpRomo/agentic-compute-proofs) checks and proves optimizations in Lean.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    A[Attention in Python] --> B["Compiler + our passes<br/>tinygrad, PyTorch or JAX"]
    B --> C[Code for a GPU, NPU or CPU]
    B -- "report on the slowest kernel" --> D[AI agent]
    D -- "edited passes" --> E["Checks and timing"]
    E -- "rejected, with the reason" --> D
    E -- "accepted: passes saved" --> B
    classDef ours fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    class D ours
```

**Each chip gets the passes that suit it:**

| Chip | What works today |
|---|---|
| **GPU** (NVIDIA and Intel) | Agents improve the passes. More than 2x faster than plain tinygrad on programs they never saw |
| **NPU** (Intel) | Runs a language model, with two passes of its own |
| **CPU** | Programs compile and run after a [small setup step](docs/SETUP.md). The tinygrad passes target GPUs and the NPU, and a JAX pass speeds up masks on the CPU |

## What you can use it for

- **Make a whole model faster.** On an RTX 5060, Qwen3.5-0.8B reads 1,000 tokens 11.8x as fast as in plain tinygrad.
- **Run a language model on an Intel NPU:** [Qwen3.5-0.8B with its real weights](docs/EVALUATION.md#a-language-model-on-the-npu).
- **See where the time goes.** [build.py](build.py) times every kernel of an attention function, ours or your own.
- **Let an agent look for a new pass,** for attention programs or a whole model. [How to start one](#try-it)
- **Speed up attention in your own tinygrad program,** on an NVIDIA or Intel GPU, with [two lines of Python](docs/SETUP.md#in-your-own-tinygrad-program).
- **Speed up your own PyTorch model** if it has masks, sigmoid attention or short inputs such as images, on an NVIDIA GPU, with [one line of Python](#in-pytorch).
- **Speed up attention in your own JAX model,** on an NVIDIA GPU or, with a causal mask or sliding window, on a CPU, [also with one line](#in-jax).
- **Let an agent try to break a pass.** With [breaker.py](breaker.py), agents found wrong answers and crashes that our checks had missed.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/model-dark.svg">
  <img alt="Reading 1,000 tokens: 232 tokens per second in plain tinygrad, 2,741 with our passes. Writing: 45 and 96." src="results/model-light.svg" width="600">
</picture>

**A whole model.** Qwen3.5-0.8B with its real weights, on an RTX 5060 laptop GPU, in tokens per second:

| | Plain tinygrad | With the agents' passes | llama.cpp |
|---|---|---|---|
| Reading 1,024 tokens | 236 | 3,453 (14.7x) | 11,484 |
| Reading 1,000 tokens | 232 | 2,741 (11.8x) | 10,966 |
| Reading 100 tokens | 216 | 1,349 (6.2x) | 10,413 |
| Writing 32 tokens | 45 | 96 (2.2x) | 165 |

llama.cpp, a program tuned by hand for language models, is still clearly faster. Short prompts gain less, because the last few
tokens of a prompt go in one at a time. [How the speed grew round by round](docs/DESIGN.md)

**Single attention programs.** Average speedup on 9 programs that no agent worked on, with 4 new kinds of attention and 5 new sizes:

| Compared with | Intel GPU | NVIDIA GPU |
|---|---|---|
| tinygrad | 2.34x | 2.09x |
| PyTorch, without `torch.compile` | 1.30x | 0.97x |
| PyTorch at its best | not measured | 0.65x |

On NVIDIA, PyTorch at its best is faster on 8 of the 9. That is the fastest of its built-in attention, `torch.compile` and
FlexAttention. [Each program](docs/EVALUATION.md#every-number)

**Intel NPU.** Two passes cut the time on the chip for 16 tokens of the same model from 278 to 162 ms (1.7x). With
the model's memory copied between steps, 16 tokens take about 0.7 s. [NPU results](docs/EVALUATION.md#the-rounds-on-an-intel-npu)

[All results, and how they were measured](docs/EVALUATION.md)

## How a round works

1. **Report.** The loop times each kernel, which is one program on the GPU. It shows the agent where the time goes and the code of the
   slowest kernel. If the current passes fail a check, fixing that comes first.
2. **Edit.** The agent changes the compiler passes. It also gets tinygrad's source and the lessons from earlier rounds.
3. **Check.** Every answer is compared with plain tinygrad's and with a more exact one: odd sizes, masks, infinities, a small model, and
   40 new random programs each time.
4. **Time.** Old and new passes take turns on the same GPU. A change stays if the programs or the model get at least 3% faster on
   average, or if the passes get shorter. No timed program may get more than 3% slower.
5. **Learn.** If a change is sent back, the agent hears why and can try twice more. At the end it writes lessons for the next agent.

**An example.** NVIDIA's fast matrix units only take 16-bit numbers, but the model multiplies 32-bit ones. An agent wrote a pass that splits
each number into a rounded 16-bit part and the remainder, sends both through the matrix units and adds the results in 32 bits. That
made reading 1.24x faster.

Agents only work on the passes. There are 16 for tinygrad, 4 for PyTorch and 2 for JAX. Compiling a program later needs no agent and no search.

## Two ideas from the agents

**Lanes share a row.** GPU threads, or lanes, run in teams. tinygrad gave each lane its own row to add up, so a team read from many
distant places. Now neighbouring lanes read neighbouring numbers in the same row, which the GPU can load together.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/idea-neighbours-dark.svg">
  <img alt="Lanes reading separate rows, then sharing one row" src="results/idea-neighbours-light.svg" width="600">
</picture>

**Never store the scores.** Attention first works out a large table of scores. This pass uses each block of scores right away, so the
table never has to go out to slow memory and back. That's the idea behind [Flash Attention](https://arxiv.org/abs/2205.14135).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/idea-one-kernel-dark.svg">
  <img alt="All scores stored, then one block at a time" src="results/idea-one-kernel-light.svg" width="600">
</picture>

The pictures are simplified. [Every idea, kept or not](docs/IDEAS.md)

## Design choices

- **Agents edit the compiler, not single kernels.** One pass applies to every program it matches, also to new ones.
- **Held-out programs.** The final numbers come from programs the agents never see.

## Try it

You need Linux or WSL, Python 3.12, and an NVIDIA or Intel GPU ([setup](docs/SETUP.md)).

```
git clone https://github.com/WarpRomo/agentic-attention
cd agentic-attention
pip install -r requirements.txt
python build.py causal --chip nvidia     # or --chip intel
```

This compiles an attention program, times it and saves the GPU code in `out/`.

### In PyTorch

```python
from pytorch.compiler import compile     # with this repo's folder on the Python path

model = compile(model)                   # instead of torch.compile(model)
```

If a mask only depends on sizes, such as a causal mask or a sliding window, the pass works it out while compiling and calls a
PyTorch kernel that skips what is hidden. Your code stays the same. A small model with a sliding window, on the RTX 5060:

| As it is | `torch.compile` | With the pass |
|---|---|---|
| 41.3 ms | 32.8 ms | 13.0 ms |

Agents in the loop wrote three more passes. Speedups are over `torch.compile`, PyTorch's best way for these programs:

- **Sigmoid attention in one kernel:** 1.3x to 3.4x faster. Apple's hand-made [FlashSigmoid](https://arxiv.org/abs/2409.04431) has the same basic idea.
- **Whole vision transformers:** 1.08x to 1.29x faster, with less padding and fewer trips to memory.

Good to know:

- **For masks, the fast kernels are PyTorch's,** mostly [FlexAttention](https://arxiv.org/abs/2412.05496). The pass is 15 to 28% slower than
  calling them by hand.
- **It leaves the rest alone:** training, masks that come from data, and attention written in a way it doesn't recognise.
- **Tested with PyTorch 2.16.0.** It uses a private part of PyTorch, so other versions may not work.

[How it works, all numbers and related work](docs/PYTORCH.md)

### In JAX

```python
from xla.compiler import jit     # with this repo's folder on the Python path

model = jit(model)               # instead of jax.jit(model)
```

The same small model in JAX:

| | `jax.jit` | With the passes |
|---|---|---|
| RTX 5060 | 45.8 ms | 14.5 ms |
| CPU | 1,016 ms | 462 ms |

- **On NVIDIA,** an agent's pass finds attention in ordinary code and calls cuDNN, NVIDIA's fast library. Calling cuDNN yourself is still faster for a
  sliding window: 0.16 ms, and 0.23 with the pass.
- **On the CPU,** a pass skips what a fixed mask hides. Without a mask it changes nothing.
- **Tested with JAX 0.12.2.** It uses private parts of JAX, so other versions may not work.

[How it works, all numbers and how well XLA fits](docs/JAX.md)

### Improve the passes

**To let an agent improve the passes** for tinygrad, PyTorch or JAX, open the repo in Claude Code and ask it to. It follows
[these instructions](.claude/skills/improve-passes/SKILL.md). A round can take up to 2.4 million
new tokens ([every round](docs/EVALUATION.md#the-rounds-on-qwen)).

## Limitations

- **Less exact in rare cases:** on NVIDIA, one pass keeps fewer digits of numbers that are far larger than the rest. That shows if they
  cancel each other out. [Examples](docs/PASSES.md#the-passes)
- **Slower with a nearly full KV cache on NVIDIA:** one new token can take 1.6 times as long as in plain tinygrad.
  [Cause and way around it](docs/PASSES.md#with-a-kv-cache)
- **Two laptop GPUs tested.** A new kind of GPU needs its own passes.
- **Tested, not proven correct.** A wrong pass can still slip through.

## More

- [What each pass does](docs/PASSES.md) and [every idea the agents tried](docs/IDEAS.md)
- [What each run taught us about the loop](docs/LOOP.md)
- [Design, files and sources](docs/DESIGN.md)
- [The PyTorch passes](docs/PYTORCH.md) and [the JAX passes](docs/JAX.md)
- [Related work](docs/PASSES.md#how-it-compares)

Apache 2.0. The code was written with Claude Code.
