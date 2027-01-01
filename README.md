# agentic-attention

An agentic system for improving ML compilers, focused on attention, the core step of most language models. AI agents write compiler
passes, which are steps that rewrite a program to run faster. Checks and timing on the real chip decide which ones stay. It works on GPUs
and an NPU, programs also run on CPUs, and it builds on [tinygrad](https://github.com/tinygrad/tinygrad).

One of three connected projects. [agentic-kernels](https://github.com/WarpRomo/agentic-kernels) is an agentic system for writing and tuning
kernels across chips, and [agentic-compute-proofs](https://github.com/WarpRomo/agentic-compute-proofs) checks and proves optimizations in Lean.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    A[Attention in Python] --> B["Compiler<br/>tinygrad + our passes"]
    B --> C[Code for a GPU or NPU]
    B -- "report on the slowest kernel" --> D[AI agent]
    D -- "edited passes" --> E["Checks and timing"]
    E -- "rejected, with the reason" --> D
    E -- "accepted: passes saved" --> B
    classDef ours fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    class D ours
```

**One loop, different kinds of chip.** Each chip gets the passes that suit it:

| Chip | What works today |
|---|---|
| **GPU** (NVIDIA and Intel) | Agents improve the passes. More than 2x faster than plain tinygrad on programs they never saw |
| **NPU** (Intel) | Runs a language model. Two passes make reading 16 tokens 1.7x faster on the chip, and one token 6% |
| **CPU** | Programs compile and run after a [small setup step](docs/SETUP.md). The passes target GPUs and the NPU |

## Results

**A whole model.** Qwen3.5-0.8B with its real weights, on an RTX 5060 laptop GPU, in tokens per second:

| | Plain tinygrad | With the agents' passes | llama.cpp |
|---|---|---|---|
| Reading 1,024 tokens | 231 | 4,045 (17.5x) | 11,484 |
| Reading 1,000 tokens | 228 | 3,080 (13.5x) | 10,966 |
| Reading 100 tokens | 213 | 1,450 (6.8x) | 10,413 |
| Writing 32 tokens | 44 | 101 (2.3x) | 165 |

llama.cpp, a program tuned by hand for language models, is still clearly faster. Short prompts gain less, because the last few
tokens of a prompt go in one at a time. Plain tinygrad reads 16 tokens at once here, which is its best setting, and ours reads 128.

The chart shows the model after each of the first seven rounds, with random weights:

![Tokens per second after each round, and what was sent back](results/qwen.svg)

**Single attention programs.** Average speedup on 9 programs that no agent worked on, with 4 new kinds of attention and 5 new sizes:

| Compared with | Intel GPU | NVIDIA GPU |
|---|---|---|
| tinygrad | 2.34x | 2.09x |
| PyTorch, without `torch.compile` | 1.30x | 0.97x |

On NVIDIA, PyTorch is faster on 6 of the 9.

**Intel NPU.** Two passes cut the time on the chip for 16 tokens of the same model from 278 to 162 ms. With
the model's memory copied between steps, 16 tokens take about 0.7 s.

The model numbers are medians of five fresh starts, the program numbers of ten. [All results, and how they were
measured](docs/EVALUATION.md)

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

Agents only work on the passes. There are 14. Compiling a program later needs no agent and no search.

## Two ideas from the agents

**Lanes share a row.** GPU threads, or lanes, run in teams. tinygrad gave each lane its own row to add up, so a team read from many
distant places. Now neighbouring lanes read neighbouring numbers in the same row, which the GPU can load together.

![Lanes reading separate rows, then sharing one row](results/idea-neighbours.svg)

**Never store the scores.** Attention first works out a large table of scores. This pass uses each block of scores right away, so the
table never has to go out to slow memory and back. That's the idea behind [Flash Attention](https://arxiv.org/abs/2205.14135).

![All scores stored, then one block at a time](results/idea-one-kernel.svg)

The pictures are simplified. [Every idea, kept or not](docs/IDEAS.md)

## Design choices

- **Agents edit the compiler, not single kernels.** One pass applies to every program it matches, also to new ones.
- **Tests, not proofs.** An agent can write any rewrite in Python, but a wrong pass can still slip through.
- **Several fresh starts.** The same code can run several percent faster or slower each time a program starts.
- **Held-out programs.** The final numbers come from programs the agents never see.

## Try it

You need Linux or WSL, Python 3.12, and an NVIDIA or Intel GPU ([setup](docs/SETUP.md)).

```
git clone https://github.com/WarpRomo/agentic-attention
cd agentic-attention
pip install -r requirements.txt
python build.py causal --chip nvidia     # or --chip intel
```

This compiles an attention program, shows the time of each kernel and saves the GPU code in `out/`.

**To let an agent improve the passes,** open the repo in Claude Code and ask it to improve the passes. It follows
[these instructions](.claude/skills/improve-passes/SKILL.md). A round takes 150,000 to 340,000 tokens as Claude Code counts them, and up to
1.35 million by the agents' own logs.

## Limitations

- **Known faults:** with very unusual numbers or programs, three passes can give wrong answers or crash.
  [Which ones, and how to avoid them](docs/PASSES.md#the-passes)
- **Slower with a KV cache:** adding several tokens at once is 1.7 to 9 times slower than plain tinygrad on the Intel GPU, and one token is
  up to 1.7 times slower on NVIDIA when the cache is nearly full. [Cause and way around it](docs/PASSES.md#slower-with-a-kv-cache)
- **Two laptop GPUs tested.** A new kind of GPU needs its own passes. On Intel's NPU, copying the
  model's memory takes longer than the computing. [NPU results](docs/EVALUATION.md#the-rounds-on-an-intel-npu)
- **Tested, not proven correct.**

## More

- [What each pass does](docs/PASSES.md) and [every idea the agents tried](docs/IDEAS.md)
- [What each run taught us about the loop](docs/LOOP.md)
- [Design, files and sources](docs/DESIGN.md)
- [Related work](docs/PASSES.md#how-it-compares)

Apache 2.0. The code was written with Claude Code.
