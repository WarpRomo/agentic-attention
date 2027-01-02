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

- **Speed up your PyTorch model** if it has masks, sigmoid attention or works on images, on an NVIDIA GPU, with [one line](#in-pytorch).
- **Speed up attention in your JAX model,** on an NVIDIA GPU or, with a causal mask or sliding window, on a CPU, [also with one line](#in-jax).
- **Let your own coding agent look for a new pass** for [PyTorch, JAX or tinygrad](#improve-the-passes).
- **Let an agent try to break a pass.** [breaker.py](breaker.py) found mistakes that our checks had missed.
- **Make a whole model faster in tinygrad,** or [run one on an Intel NPU](docs/EVALUATION.md#a-language-model-on-the-npu).

## Results

Every PyTorch and JAX program that our passes change, against the fastest way that we timed without them. Each dot is one program:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/best-dark.svg">
  <img alt="Times as fast as the fastest way we timed. PyTorch, sigmoid, against max-autotune or by hand: 0.69x to 1.33x; PyTorch, vision, against max-autotune: 1.02x to 1.31x; PyTorch, masks, against its fast kernels, by hand: 0.65x to 0.88x; JAX, NVIDIA GPU, against cuDNN by hand *: 0.70x to 1.39x; JAX, CPU, against jax.jit: 1.04x to 4.11x" src="results/best-light.svg" width="600">
</picture>

The PyTorch times are from commit 60fdaf0. The passes check more since then. For programs with a mask that adds work, and it isn't in these times.

| | Compared with | With our passes |
|---|---|---|
| **PyTorch:** 5 programs with sigmoid attention | `torch.compile` | 1.3x to 3.1x faster |
| The same | `max-autotune`, its fastest kind | 0.69x and 0.91x on two, 1.33x to 1.47x on three |
| 4 of them, without the odd size | [triton-sigmoid](https://pypi.org/project/triton-sigmoid/), a kernel made by hand | 1.42x on one, and about even on three (0.97x to 1.05x) |
| Vision transformers with random weights | `max-autotune`, its fastest kind | 1.02x to 1.31x faster |
| Attention with a mask | PyTorch's fast kernels, called by hand | 0.65x to 0.88x |
| **JAX on NVIDIA:** causal mask | cuDNN, called by hand | 1.13x to 1.20x faster |
| Sliding window | cuDNN, called by hand | 0.70x |
| Five other programs | cuDNN, called by hand | 0.92x to 1.09x |
| One other program, `cosine` | `jax.jit`. By hand wasn't timed | 1.39x faster |
| **JAX on a CPU:** causal mask | `jax.jit` | 1.04x to 1.37x faster |
| Sliding window | `jax.jit` | 4.1x faster |
| **tinygrad:** Qwen3.5-0.8B reading 1,024 tokens, NVIDIA | llama.cpp, tuned by hand | 0.30x (3,453 and 11,484 tokens per second) |
| The same | plain tinygrad | 14.7x faster |
| 9 programs kept from the agents, NVIDIA | PyTorch at its best, without `max-autotune` | 0.65x |
| The same, on NVIDIA and Intel GPUs | plain tinygrad | 2.09x and 2.34x faster |
| **Intel NPU:** 16 tokens of Qwen, time on the chip | the same without our passes | 1.7x faster |

For masks, the PyTorch pass calls those fast kernels for you, which makes ordinary code 4.4x as fast as with `torch.compile`, on average.
`max-autotune` is PyTorch's slow mode, which times many kernels while it compiles. We timed it as shipped and with its settings changed, and
[the fastest kind counts](docs/PYTORCH.md#speed). As shipped, it was slower than our passes on all 17 programs.
On other models it can be faster, as in one trial on a small vision transformer. [The test on models that other people wrote](docs/MODELS.md) is planned and not done.
Medians of three to ten starts on an RTX 5060 laptop GPU and an Intel Core Ultra 7 255HX.
Every program in [PyTorch](docs/PYTORCH.md#speed), [JAX](docs/JAX.md#speed) and [tinygrad](docs/EVALUATION.md#every-number), [more on Qwen](docs/DESIGN.md#the-qwen-rounds),
[the NPU](docs/EVALUATION.md#the-rounds-on-an-intel-npu)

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

**An example in PyTorch and JAX.** A small model with a sliding window and random weights, written in the ordinary way:

| | The compiler alone | With our passes |
|---|---|---|
| PyTorch, RTX 5060 | 32.8 ms | 13.0 ms |
| JAX, RTX 5060 | 45.8 ms | 14.5 ms |
| JAX, CPU | 1,016 ms | 462 ms |

The passes are for using a model, not for training it. They leave attention alone that is written in a way they don't recognise. Tested with
PyTorch 2.16.0 and JAX 0.12.2. They use private parts of both, so other versions may not work.

[How the PyTorch passes work](docs/PYTORCH.md), [how the JAX passes work](docs/JAX.md)

### In tinygrad

This compiles an attention program, times it and saves the GPU code in `out/`. You need Python 3.12 and an NVIDIA or Intel GPU
([setup](docs/SETUP.md), [your own program](docs/SETUP.md#in-your-own-tinygrad-program)).

```
git clone https://github.com/WarpRomo/agentic-attention
cd agentic-attention
pip install -r requirements.txt
python build.py causal --chip nvidia     # or --chip intel
```

### Improve the passes

Open the repo in your coding agent and ask it to improve the passes for PyTorch, JAX or tinygrad. [AGENTS.md](AGENTS.md) tells it how. Or let
the loop start any agent that runs from the command line:

```
python build.py --improve --agent "<command>" --chip nvidia --max-tokens 1000000
```

All real rounds were done with Claude Code, and we haven't tried another agent. A round has used up to 2.4 million new tokens.

## How it works

1. **Report.** The loop times each kernel, which is one program on the chip, and shows the agent the slowest one and its code.
2. **Edit.** The agent changes the compiler passes. It also gets the compiler's source and the lessons from earlier rounds.
3. **Check.** Every answer is compared with the same compiler's without our passes, and with a more exact one: odd sizes, masks,
   infinities, small models, and 40 new random programs each time.
4. **Time.** Old and new passes take turns on the same chip. A change stays if the programs or the model get at least 3% faster on
   average, or if the passes get shorter. No timed program may get more than 3% slower, except when a change repairs wrong answers.
5. **Learn.** If a change is sent back, the agent hears why and can try twice more. At the end it writes lessons for the next agent.

There are 4 passes for PyTorch, 2 for JAX and 16 for tinygrad. Agents in the loop wrote most of them, and a few were written directly with
Claude Code. Compiling a program later needs no agent and no search.

## What an agent found

**Never store the scores.** Attention first works out a large table of scores. One agent's pass for tinygrad, and another's for
sigmoid attention in PyTorch, use each block of scores right away. So the table never goes out to slow memory and back. That's the idea behind
[Flash Attention](https://arxiv.org/abs/2205.14135) and [FlashSigmoid](https://arxiv.org/abs/2409.04431).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/idea-one-kernel-dark.svg">
  <img alt="All scores stored, then one block at a time" src="results/idea-one-kernel-light.svg" width="600">
</picture>

Simplified. [Every idea, kept or not](docs/IDEAS.md)

## How we test and measure

- **Answers:** hundreds of checks for each compiler, and agents that try to break a pass. This is testing, not proof.
- **Speed:** versions take turns in fresh starts, against the fastest way that we timed.
- **Programs kept from the loop's agents** are part of the final tests. We wrote them ourselves, and we wrote or repaired a few passes
  knowing them.
- **Each agent round ran once.** So a round shows what an agent can do, not how often.

[Every main claim, how sure we are, and what would prove it wrong](docs/CLAIMS.md)

## Limitations

- **What the passes support.** The [PyTorch](docs/PYTORCH.md#what-the-passes-support) passes check the sizes, types, masks and changes in place of a program, and
  leave what they don't support to PyTorch. Code inside `vmap` and tensors over 2^31 numbers are examples. Some models get no speedup, such as those that call
  built-in attention with settings by name. One kind of input can give NaN where it shouldn't, in the same list. [JAX](docs/JAX.md#limits) has its own list.
- **Tested, not proved.** The checks are large but can't cover every program.
- **Less exact in rare cases:** in tinygrad on NVIDIA, one pass keeps fewer digits of numbers that are far larger than the rest. That shows
  if they cancel each other out. [Examples](docs/PASSES.md#the-passes)
- **Slower with a nearly full KV cache** in tinygrad on NVIDIA: one new token can take 1.6 times as long.
  [Cause and way around it](docs/PASSES.md#with-a-kv-cache)
- **The NPU is slow in practice:** with the model's memory copied between steps, 16 tokens take about 0.7 s.
- **One laptop tested.** A new kind of GPU needs its own passes.

## More

[Related work](docs/PASSES.md#how-it-compares) · [All results](docs/EVALUATION.md) · [What each pass does](docs/PASSES.md) ·
[What each run taught us](docs/LOOP.md) · [Design and files](docs/DESIGN.md)

Apache 2.0. The code was written with Claude Code.
