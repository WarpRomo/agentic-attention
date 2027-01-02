# agentic-attention

An agentic system for improving ML compilers, focused on attention, the core step of most language models. AI agents write compiler
passes, which are steps that rewrite a program to run faster. Checks and timing on the real chip decide which ones stay. The passes plug
into [PyTorch](docs/PYTORCH.md), [JAX](docs/JAX.md) and [tinygrad](https://github.com/tinygrad/tinygrad), on GPUs, CPUs and an NPU.

One of three connected projects. [agentic-kernels](https://github.com/WarpRomo/agentic-kernels) is an agentic system for writing and tuning
kernels across chips, and [agentic-compute-proofs](https://github.com/WarpRomo/agentic-compute-proofs) checks and proves optimizations in Lean.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    A[Attention in Python] --> B["Compiler + our passes<br/>PyTorch, JAX or tinygrad"]
    B --> C[Code for a GPU, NPU or CPU]
    B -- "report on the slowest kernel" --> D[AI agent]
    D -- "edited passes" --> E["Checks and timing"]
    E -- "rejected, with the reason" --> D
    E -- "accepted: passes saved" --> B
    classDef ours fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    class D ours
```

## What you can use it for

- **Speed up your PyTorch model** if it has masks, sigmoid attention or short inputs such as images, on an NVIDIA GPU, with [one line](#in-pytorch).
- **Speed up attention in your JAX model,** on an NVIDIA GPU or, with a causal mask or sliding window, on a CPU, [also with one line](#in-jax).
- **Let an agent look for a new pass** for [PyTorch, JAX or tinygrad](#improve-the-passes).
- **Let an agent try to break a pass.** [breaker.py](breaker.py) found mistakes that our checks had missed.
- **Make a whole model faster in tinygrad,** or [run one on an Intel NPU](docs/EVALUATION.md#a-language-model-on-the-npu).

## Results in PyTorch and JAX

Every program that our passes change, against the fastest way we know without them. Each dot is one program:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/best-dark.svg">
  <img alt="Times as fast as the best alternative. PyTorch, sigmoid, against torch.compile: 1.5x to 3.3x; PyTorch, vision, against torch.compile: 1.1x to 1.8x; PyTorch, masks, against its fast kernels, by hand: 0.8x to 0.9x; JAX, NVIDIA GPU, against cuDNN by hand *: 0.7x to 1.4x; JAX, CPU, against jax.jit: 1.0x to 4.1x" src="results/best-light.svg" width="600">
</picture>

| | Best alternative | With our passes |
|---|---|---|
| **PyTorch:** sigmoid attention | `torch.compile` | 1.5x to 3.3x faster |
| Vision transformers, whole and in parts | `torch.compile` | 1.04x to 1.77x faster |
| Attention with a mask | PyTorch's fast kernels, called by hand | **15 to 28% slower** |
| **JAX on NVIDIA:** causal mask | cuDNN, called by hand | 1.13x to 1.20x faster |
| Sliding window | cuDNN, called by hand | **0.70x, so slower** |
| Six other programs | cuDNN by hand, one `jax.jit` | 0.92x to 1.39x |
| **JAX on a CPU:** causal mask | `jax.jit` | 1.04x to 1.37x faster |
| Sliding window | `jax.jit` | 4.1x faster |

For masks, the PyTorch pass calls those fast kernels for you, which makes ordinary code 4.4x as fast as with `torch.compile`.
Medians of three starts on an RTX 5060 laptop GPU and an Intel Core Ultra 7 255HX.
[Every PyTorch program](docs/PYTORCH.md#speed), [every JAX program](docs/JAX.md#speed)

## Use it on your model

You need Linux or WSL, and this repo's folder on the Python path. Your model's code stays the same.

### In PyTorch

```python
from pytorch.compiler import compile

model = compile(model)      # instead of torch.compile(model)
```

### In JAX

```python
from xla.compiler import jit

model = jit(model)          # instead of jax.jit(model)
```

**An example.** A small model with a sliding window and random weights, written in the ordinary way:

| | The compiler alone | With our passes |
|---|---|---|
| PyTorch, RTX 5060 | 32.8 ms | 13.0 ms |
| JAX, RTX 5060 | 45.8 ms | 14.5 ms |
| JAX, CPU | 1,016 ms | 462 ms |

The passes are for using a model, not for training it. They leave attention alone that is written in a way they don't recognise. Tested with
PyTorch 2.16.0 and JAX 0.12.2. They use private parts of both, so other versions may not work.

[How the PyTorch passes work](docs/PYTORCH.md), [how the JAX passes work](docs/JAX.md)

## How a round works

1. **Report.** The loop times each kernel, which is one program on the chip, and shows the agent the slowest one and its code.
2. **Edit.** The agent changes the compiler passes. It also gets the compiler's source and the lessons from earlier rounds.
3. **Check.** Every answer is compared with the same compiler's without our passes, and with a more exact one: odd sizes, masks,
   infinities, small models, and 40 new random programs each time.
4. **Time.** Old and new passes take turns on the same chip. A change stays if the programs or the model get at least 3% faster on
   average, or if the passes get shorter. No timed program may get more than 3% slower.
5. **Learn.** If a change is sent back, the agent hears why and can try twice more. At the end it writes lessons for the next agent.

There are 4 passes for PyTorch, 2 for JAX and 16 for tinygrad. Agents in the loop wrote most of them, and a few were written directly with
Claude Code. Compiling a program later needs no agent and no search. The final tests include programs that the agents never see.

**An example: never store the scores.** Attention first works out a large table of scores. One agent's pass for tinygrad, and another's for
sigmoid attention in PyTorch, use each block of scores right away. So the table never goes out to slow memory and back. That's the idea behind
[Flash Attention](https://arxiv.org/abs/2205.14135) and [FlashSigmoid](https://arxiv.org/abs/2409.04431).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/idea-one-kernel-dark.svg">
  <img alt="All scores stored, then one block at a time" src="results/idea-one-kernel-light.svg" width="600">
</picture>

Simplified. [Every idea, kept or not](docs/IDEAS.md)

## Results in tinygrad

**A whole model.** Qwen3.5-0.8B with its real weights, on the RTX 5060, in tokens per second:

| | Plain tinygrad | With our passes | llama.cpp |
|---|---|---|---|
| Reading 1,024 tokens | 236 | 3,453 (14.7x) | 11,484 |
| Reading 100 tokens | 216 | 1,349 (6.2x) | 10,413 |
| Writing 32 tokens | 45 | 96 (2.2x) | 165 |

llama.cpp, a program tuned by hand for language models, is clearly faster. [More lengths, and how the speed grew](docs/DESIGN.md#the-qwen-rounds)

**Nine attention programs that no agent worked on.** On average 2.34x faster than plain tinygrad on the Intel GPU and 2.09x on NVIDIA.
PyTorch at its best is faster on 8 of the 9 on NVIDIA, and ours reach 0.65x of its speed on average. [Each program](docs/EVALUATION.md#every-number)

**Intel NPU.** Two passes cut the time on the chip for 16 tokens of Qwen from 278 to 162 ms. With the model's memory copied between steps,
it's about 0.7 s. [NPU results](docs/EVALUATION.md#the-rounds-on-an-intel-npu)

## Try it

This compiles an attention program in tinygrad, times it and saves the GPU code in `out/`. You need Linux or WSL, Python 3.12, and an
NVIDIA or Intel GPU ([setup](docs/SETUP.md)).

```
git clone https://github.com/WarpRomo/agentic-attention
cd agentic-attention
pip install -r requirements.txt
python build.py causal --chip nvidia     # or --chip intel
```

### Improve the passes

Open the repo in Claude Code and ask it to improve the passes for PyTorch, JAX or tinygrad. It follows
[these instructions](.claude/skills/improve-passes/SKILL.md). A round can take up to 2.4 million new tokens.

## Limitations

- **Tested, not proven correct.** A wrong pass can still slip through.
- **Less exact in rare cases:** in tinygrad on NVIDIA, one pass keeps fewer digits of numbers that are far larger than the rest. That shows
  if they cancel each other out. [Examples](docs/PASSES.md#the-passes)
- **Slower with a nearly full KV cache** in tinygrad on NVIDIA: one new token can take 1.6 times as long.
  [Cause and way around it](docs/PASSES.md#with-a-kv-cache)
- **One laptop tested.** A new kind of GPU needs its own passes.

## More

[All results](docs/EVALUATION.md) · [What each pass does](docs/PASSES.md) · [What each run taught us](docs/LOOP.md) ·
[Design and files](docs/DESIGN.md) · [Related work](docs/PASSES.md#how-it-compares)

Apache 2.0. The code was written with Claude Code.
