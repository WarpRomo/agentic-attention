# Agentic Attention Compiler

A compiler for attention on GPUs. When it makes slow code, an AI agent teaches it a fix, and it uses that fix by
itself from then on.

**Some words first.** *Attention* is the step in a language model where each word looks at the others. A *compiler*
turns your code into GPU code in steps, and a step that changes the code is called a **pass**. A GPU has many *lanes*,
which do the same work on different numbers. One of our passes, for example, notices when lanes that work together
would each read from a far-apart place, and makes them read side by side instead. A *kernel* is one program that the
GPU runs.

```mermaid
flowchart TB
    A[attention in Python] --> B[compiler + saved passes]
    B --> C[fast GPU code]
    B -- "report: slowest step, its code,<br/>which passes fired" --> D[agent]
    D -- "changed passes" --> E["right on every test? faster, or shorter?<br/>nothing slower?"]
    E -- "no, and why" --> D
    E -- "yes: saved" --> B
```

You write attention in plain [tinygrad](https://github.com/tinygrad/tinygrad), the compiler this one builds on. Each
fix an agent finds is saved as a pass. After that, no agent and no search is needed.

## Results

- **An agent plus a normal compiler beats the compiler alone.** On attention the agents never worked on, the code is
  on average 2.3x faster than plain tinygrad on Intel and 2.0x on NVIDIA.
- **The same loop worked on two very different GPUs:** the one built into an Intel laptop chip, and an NVIDIA RTX 5060
  Laptop. Only these two have been shown. A new chip still needs its own passes, and finding them is the agent's job.

| Average speedup | Intel, practice | Intel, new | NVIDIA, practice | NVIDIA, new |
|---|---|---|---|---|
| Before the agents \* | 1.20x | 1.23x | 1.00x | 1.00x |
| After \* | 3.40x | 2.29x | 3.12x | 2.07x |
| **After, ten starts** | 3.54x (3.50 to 3.59) | 2.34x (2.31 to 2.35) | 2.99x (2.97 to 3.08) | 2.02x (1.99 to 2.05) |
| Against PyTorch, ten starts | 1.32x (1.29 to 1.35) | 1.30x (1.27 to 1.34) | 0.86x (0.84 to 0.92) | 0.93x (0.88 to 0.98) |

Above 1x, ours is faster. The first three rows compare with plain tinygrad. *Practice* is the 7 programs the agents
worked on. *New* is 9 they didn't: four new attention types, and five new sizes of known types.

\* Both from one earlier run. "Before" is two starting passes, made with Claude Code outside the loop. A later step
that merged the early agents' ideas was made that way too. The other rows are medians of ten fresh starts, with the
lowest and highest start in brackets.

**PyTorch still wins on NVIDIA** on 6 of the 9 new programs: all five new sizes, and cosine attention. There ours
averages 1.51x against PyTorch on the four new types, but only 0.63x on the five new sizes.
[Every number](docs/EVALUATION.md)

![Speed on every program](results/speed.svg)

## Try it

You need Linux or WSL, Python 3.12, and an NVIDIA or Intel GPU with its driver ([Intel driver steps](docs/SETUP.md)).

```
pip install -r requirements.txt
python build.py causal --chip nvidia          # or --chip intel
python -m pytest tests                        # needs no GPU. Set DEV=CL or DEV=CUDA to test a chip too
```

Compiling one attention function takes about a second. `build.py` prints the time of every step and which passes
changed it, and saves the GPU code in `out/`.

**Your own attention type.** Write it as a function in any file and give the shapes of its inputs. For example,
[examples/my_attention.py](examples/my_attention.py) lets every token see a shared prefix. No pass was written for it,
and it got 5.7x faster on Intel and 2.1x on NVIDIA:

```
python build.py examples/my_attention.py:prefix --chip intel --shapes 1x16x1024x64 1x16x1024x64 1x16x1024x64
```

To run the agent loop or add a chip, see [docs/SETUP.md](docs/SETUP.md).

## A real handoff

Round 1 of the long run, from [its log](results/long-run.json):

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
[All passes, with code before and after](docs/PASSES.md)

## How it compares

| | What the agent is given | What it edits | Who checks | What you keep |
|---|---|---|---|---|
| [KernelAgent](https://github.com/meta-pytorch/KernelAgent) | A Triton kernel, hardware counters, and what earlier tries showed. Several agents work in parallel | The kernel | Answers compared with PyTorch, then timed | The best kernel |
| [TLX Agent](https://github.com/facebookexperimental/triton/tree/main/third_party/tlx/tools/agents/kernel_optimization) | A Triton or TLX kernel, timings and profiles | The kernel. In tuning mode, only the rules that choose its settings | A fixed controller tests, times, and promotes or rejects | The best kernel, or rules that choose settings by shape |
| [Helion's LLM tuner](https://pytorch.org/blog/from-minutes-to-seconds-llm-guided-autotuning-for-helion-kernels/) | A Helion kernel, its input shapes, the GPU, and the best settings so far | Only the settings | Helion compiles and times each one | The best settings for that kernel |
| [KCert](https://arxiv.org/abs/2612.18795) | A reference kernel, rules for valid inputs and allowed error, the GPU, and measurements | Which passes to apply. Another agent can add passes | A proof checker for each pass, a validator each time one is used, then timing | A library of proved passes, and the kernel a search found with it |
| **Ours** | The slowest step, its code, and which passes changed it | The compiler's passes | The compiler tests answers and times every practice program | Passes that then work with no agent or search |

Most of these improve one kernel, or how its settings are chosen. Ours improves the compiler, and so does KCert, whose
passes are proved while ours are only tested. The setups differ, so speedups can't be compared across rows. [More
related work](docs/PASSES.md#related-work)

## How much should agents get to hear?

Six agents got the same task on Intel, two per setup:

| Setup | Speedup on practice programs, two runs | Lines | Tokens |
|---|---|---|---|
| One try, no feedback | 1.39x, 1.40x | 220, 219 | 165k, 156k |
| Three tries, told why it failed | 1.40x, 1.40x | 204, 168 | 144k, 167k |
| The same, plus earlier lessons | 1.76x, 1.73x | 203, 195 | 114k, 113k |

Lessons helped most, but it's two runs each, so treat it as a hint.

## Limits

- **Scope.** Two laptop GPUs (the one built into a Core Ultra 7 255HX, and an RTX 5060 Laptop), attention only, one
  model as the agent (Claude Opus 5.6), and 16-bit numbers for most of the gains.
- **Tested, not proved.** All 210 checks per chip passed. A few overflow cases differ from plain tinygrad.
- **Not all by agents.** The first two passes and the merge of the early ideas were made with Claude Code outside the
  loop, and each round's agent got a hint about where to look.
- **How new the new programs are.** They were chosen for this project, not by an outsider. The first ten agents could
  have opened the file, and their transcripts show that none did. Whoever merged the passes (the main Claude Code
  session) knew what was in it.
- **Averages hide a lot.** One token of Gated DeltaNet gains nothing. A whole GPT-2-sized model with random weights
  gets 3.1x faster on Intel but only 1.2x on NVIDIA.

[How all of this was tested](docs/EVALUATION.md#how-it-was-tested)

The code was written with Claude Code. Apache 2.0 license.
