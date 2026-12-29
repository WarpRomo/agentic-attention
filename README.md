# A small attention compiler that agents help build

It turns attention written in plain [tinygrad](https://github.com/tinygrad/tinygrad) into faster GPU code, on an Intel
and an NVIDIA laptop GPU. When something is slow, the compiler hands a report to an AI agent, and the agent hands back
a **pass**: a piece of compiler code that is then used by itself, with no agent and no search. Most passes are small
general rules. One is a whole kernel design.

```mermaid
flowchart LR
    A[attention in Python] --> B[compiler<br/>+ saved passes]
    B --> C[fast GPU code]
    B -- "report: slowest step,<br/>its code, which passes fired" --> D[agent]
    D -- "changed passes" --> E{right on every test?<br/>faster, or shorter?<br/>nothing slower?}
    E -- "no, and why" --> D
    E -- yes --> B
```

On attention types and sizes the agents never worked on, the compiler's code is on average **2.3x faster than plain
tinygrad on Intel and 2.1x on NVIDIA**. Compiling takes under a second. Above 1x, ours is faster:

| Average speedup | Intel, vs plain | vs PyTorch | NVIDIA, vs plain | vs PyTorch |
|---|---|---|---|---|
| Four new attention types | 2.01x | 1.28x | 2.16x | 1.53x |
| Five new sizes of known types | 2.51x | 1.23x | 2.01x | 0.69x |
| All nine | 2.27x | 1.25x | 2.08x | 0.98x |

So on NVIDIA, PyTorch is still clearly faster at the well-known types, which it has hand-tuned kernels for.

![Speed on every program](results/speed.svg)

## Try it

You need Linux or WSL, Python 3.12, and an NVIDIA or Intel GPU with its driver.

```
pip install -r requirements.txt
python build.py causal --chip nvidia          # or --chip intel
python -m pytest tests                        # needs no GPU. Set DEV=CL or DEV=CUDA to test a chip too
```

**Intel driver.** Install the OpenCL loader with `sudo apt install ocl-icd-libopencl1 clinfo`, then the `.deb` files
from [Intel's releases](https://github.com/intel/compute-runtime/releases) as their page describes. `clinfo -l` should
list your GPU. Don't use Ubuntu 24.04's own `intel-opencl-icd` (23.43): on this GPU it crashes even in plain tinygrad.
Tested in a throwaway copy of an Ubuntu 24.04 system, with the loader from `apt` and the files of Intel's release
26.44.40734.8 copied to their usual places, not with the `.deb` installer itself.

`build.py` prints the time of every step and which passes changed it, and saves the GPU code in `out/`.

**Your own attention type.** Write it as a function in any file and give the shapes of its inputs. For example,
[examples/my_attention.py](examples/my_attention.py) lets every token see a shared prefix. No pass was written for it,
and it got 5.7x faster on Intel and 2.1x on NVIDIA:

```
python build.py examples/my_attention.py:prefix --chip intel --shapes 1x16x1024x64 1x16x1024x64 1x16x1024x64
```

**Your own chip.** Add its tinygrad name to `DEVICES` in `build.py` and `open_chip` in `compiler.py`. It works right
away in plain tinygrad, and passes join in once you add the chip to their `CHIPS`. Tried with a CPU: it compiled and
ran, but no pass helped, because they are about GPU lanes. A new chip needs its own passes, which is what the agent is
for.

**The agent.** `--improve` does one handoff:

```
python build.py causal --chip nvidia --improve
```

It prints a prompt file to give to any coding agent, and waits. The setup test and all four rounds were made this way,
with Claude Opus 5.6 running as subagents of a Claude Code session. `--agent claude` should start Claude Code by
itself, but that hasn't been tried, and it costs money.

## From attention to GPU code

| Stage | What happens | Whose |
|---|---|---|
| Attention code | A Python function like the ones in [programs.py](programs.py) | yours |
| Graph | The whole computation, before it's cut into kernels | tinygrad |
| | `one_kernel`, `skip_masked`, `even_sizes` and `shared_heads` rewrite it here | **passes** |
| Loops | Each kernel as a few nested loops | tinygrad |
| | `neighbours` and `intel_matmul` choose how lanes and unrolling cut them up | **passes** |
| Nearly finished code | `block_reads` changes how memory is read | **passes** |
| OpenCL or PTX | The text the GPU driver compiles | tinygrad |
| Checked and timed | The answer is compared with a 32-bit one, then each version is timed in turn | [measure.py](measure.py) |

tinygrad itself isn't changed. [compiler.py](compiler.py) plugs the passes in, in 136 lines.

**An example.** A softmax needs the largest score in every row. tinygrad gives each lane its own row, so 32 lanes read
from 32 far-apart places:

```c
int row = (group<<17) + (lane<<12) + (i<<2);             // each lane is 4,096 numbers from the next
half4 a = *((__global half4*)(scores + row));
```

With `neighbours` and `block_reads`, 16 lanes stand side by side on one row, read it together, and combine their
results at the end:

```c
half4 a = as_half4(intel_sub_group_block_read_us4(scores + (group<<12) + (team<<10) + (i<<6)));
```

(Variables renamed.) For 64 small heads on Intel, the step that adds up the rows went from 82 to 3 ms.

## A real handoff

Round 1 of the long run, from [its log](results/long-run.json):

1. **Compiler to agent.** `causal` on NVIDIA takes 1.61 ms in five steps. The slowest is the last matrix multiply.
2. **Agent to compiler.** A new pass that does all of softmax attention in one kernel, so the scores never go through
   memory.
3. **Compiler: no.** "Not enough gain: 1.008x on average, and it needs 1.03x."
4. **The agent looks into it.** The pass never ran. tinygrad had kept an old copy of the function the pass plugs into,
   which was a bug in `compiler.py`. The agent worked around it and handed in again.
5. **Compiler: yes.** 1.63x on average, with 237 more lines.

The compiler decides, not the agent. A change must give right answers everywhere, make the practice programs 1.03x
faster or save 10 lines, and make no program slower than 0.97x. That last rule also costs speed: one hand-in was 1.60x
faster on average but was sent back because one program came out at 0.95x. The version accepted instead was 1.40x.

## The passes

| Pass | Lines | Chips | What it does | Speedup it adds: Intel | NVIDIA |
|---|---|---|---|---|---|
| [neighbours](passes/neighbours.py) | 89 | both | Neighbouring lanes read neighbouring numbers | 2.04x * | 1.05x |
| [intel_matmul](passes/intel_matmul.py) | 81 | Intel | Matrix multiply for 16 lanes that share what they read | 2.56x * | |
| [block_reads](passes/block_reads.py) | 78 | Intel | One read serves 16 lanes | 1.17x | |
| [shared_heads](passes/shared_heads.py) | 34 | both | Don't compute repeated heads twice | 1.09x | 1.00x |
| [one_kernel](passes/one_kernel.py) | 264 | NVIDIA | Softmax attention in a single kernel | | 1.70x |
| [skip_masked](passes/skip_masked.py) | 194 | Intel | Skip blocks that the mask hides | 1.26x | |
| [even_sizes](passes/even_sizes.py) | 159 | both | Round awkward sizes up | 1.27x | 1.47x |

The speedup is what you lose, on average over the 8 practice programs, by switching that one pass off. \*
`skip_masked` builds on these two, so it goes off with them.

**There are two kinds.** The first four are rules about loops and reads, and know little or nothing about attention.
The last three recognise attention. `one_kernel` in particular swaps in a whole kernel design, much like a
hand-written [Flash Attention](https://arxiv.org/abs/2205.14135), so it isn't a small rule at all.

| Average over plain tinygrad | Lines | Intel, practice | Intel, new | NVIDIA, practice | NVIDIA, new |
|---|---|---|---|---|---|
| Loop rules only | 282 | 2.73x | 2.20x | 1.94x | 1.48x |
| All passes | 899 | 3.40x | 2.29x | 3.12x | 2.07x |

On Intel the small rules do nearly all the work on the new programs. On NVIDIA the big kernel matters.

**What carries over**

| Trick | To other attention types | To the other chip |
|---|---|---|
| Neighbouring lanes | Yes, most types | Yes. A bigger win on Intel, where it helps most softmax steps |
| Undo repeated heads | No, only grouped-query | Yes on Intel (1.95x there). On NVIDIA `one_kernel` now covers the normal case |
| 16-lane matrix multiply, block reads | Yes, nearly all | No, they need Intel's own instructions |
| One kernel | Yes, all softmax types, even new ones | Not tried |
| Skip masked blocks | Only masked types | Not yet: on NVIDIA, masked blocks are still computed |
| Even sizes | Yes, but only at awkward sizes | Yes |
| *Any of them* | One token of Gated DeltaNet: no (0.99x to 1.07x) | |

## Over time

![Speed and lines per version](results/rounds.svg)

- **By hand:** two passes to get started, written with Claude Code but outside the loop.
- **First agents:** ten short agent runs. Two of their passes were kept right away.
- **Merged:** the best ideas from all ten, combined into general passes. This too was done outside the loop.
- **Rounds 1 to 4:** one agent per round, through the loop above. NVIDIA's jump in round 1 is `one_kernel`. After round
  3 was accepted, two problems its checks had missed were fixed: a crash with partly changed masks, found by the tests,
  and a slowdown with masks read from memory, found by the agent.

It levels off. On new programs, rounds 3 and 4 added nothing on average. Round 4 fixed awkward sizes, which the
averages don't include: causal attention with 1,000 tokens became 14x faster than plain tinygrad on Intel and 24x on
NVIDIA.

**How much should agents get to hear?** Before the long run, six agents got the same task on Intel:

| Setup | Speedup on practice programs, two runs | Lines | Tokens |
|---|---|---|---|
| One try, no feedback | 1.39x, 1.40x | 220, 219 | 165k, 156k |
| Three tries, told why it failed | 1.40x, 1.40x | 204, 168 | 144k, 167k |
| The same, plus earlier lessons | 1.76x, 1.73x | 203, 195 | 114k, 113k |

Lessons helped most, though two runs each is little evidence. Two hand-ins were sent back, for programs at 0.95x and
0.96x. That is close to timing noise: timed again, the second came out at 0.99x and 1.01x. The original decisions
stand here, and since then the compiler times close calls twice. [All runs](results/setups.json)

## Every number

<!-- python charts.py prints these tables -->
**New types and sizes, kept from the agents** (ms: plain tinygrad / ours / PyTorch)

| Program | Intel | vs plain | vs PyTorch | NVIDIA | vs plain | vs PyTorch |
|---|---|---|---|---|---|---|
| cosine | 38.9 / 18.7 / 19.8 | 2.08x | 1.06x | 2.40 / 0.99 / 0.84 | 2.43x | 0.85x |
| cross | 19.1 / 9.9 / 11.3 | 1.93x | 1.14x | 1.01 / 0.62 / 0.96 | 1.62x | 1.54x |
| alibi | 23.5 / 11.7 / 19.2 | 2.01x | 1.64x | 2.10 / 0.56 / 1.05 | 3.73x | 1.86x |
| sigmoid | 28.7 / 14.1 / 19.2 | 2.04x | 1.37x | 1.38 / 0.92 / 2.07 | 1.49x | 2.25x |
| normal-long | 93.9 / 22.6 / 28.4 | 4.16x | 1.26x | 4.67 / 0.96 / 0.68 | 4.86x | 0.70x |
| normal-odd-size | 32.8 / 13.5 / 14.7 | 2.42x | 1.09x | 2.03 / 0.66 / 0.45 | 3.10x | 0.69x |
| causal-short | 39.8 / 6.1 / 6.2 | 6.50x | 1.01x | 1.03 / 0.53 / 0.25 | 1.93x | 0.48x |
| linear-small-heads | 5.5 / 3.6 / 3.5 | 1.52x | 0.96x | 0.78 / 0.68 / 0.47 | 1.15x | 0.69x |
| gated-deltanet-token-big | 1.30 / 1.30 / 2.75 | 1.00x | 2.12x | 0.25 / 0.25 / 0.24 | 0.99x | 0.95x |
| **average** | | **2.27x** | **1.25x** | | **2.08x** | **0.98x** |

**Practice programs** (ms: plain tinygrad / ours / PyTorch)

| Program | Intel | vs plain | vs PyTorch | NVIDIA | vs plain | vs PyTorch |
|---|---|---|---|---|---|---|
| normal | 37.6 / 17.2 / 16.0 | 2.18x | 0.93x | 2.11 / 0.84 / 0.66 | 2.51x | 0.78x |
| normal-small-heads | 126.5 / 20.8 / 26.2 | 6.08x | 1.26x | 3.55 / 0.88 / 0.62 | 4.04x | 0.71x |
| causal | 75.6 / 10.7 / 10.8 | 7.05x | 1.01x | 2.44 / 0.90 / 0.42 | 2.71x | 0.47x |
| sliding-window | 158.0 / 7.3 / 37.5 | 21.68x | 5.15x | 4.49 / 0.92 / 1.35 | 4.88x | 1.46x |
| grouped-query | 40.8 / 19.3 / 16.4 | 2.12x | 0.85x | 9.72 / 0.85 / 0.67 | 11.40x | 0.79x |
| linear | 7.3 / 4.8 / 2.7 | 1.51x | 0.56x | 0.67 / 0.45 / 0.83 | 1.49x | 1.87x |
| gated-deltanet-token | 1.27 / 1.27 / 2.78 | 1.00x | 2.19x | 0.23 / 0.23 / 0.16 | 0.98x | 0.68x |
| causal-1000-tokens | 182.3 / 12.7 / 10.7 | 14.35x | 0.85x | 26.19 / 1.09 / 0.43 | 23.96x | 0.40x |
| **average** | | **3.50x** | **1.30x** | | **3.01x** | **0.87x** |

"vs" columns say how many times faster ours is, so below 1x means slower. The average leaves out `causal-1000-tokens`,
which was added late. PyTorch gets the faster of its built-in attention and the same formula written out. The practice
table is the median of [three repeat runs](results/repeat.json). The new programs were timed once.

**Where ours is slower**
- **NVIDIA, against PyTorch:** most softmax attention, worst for causal (0.47x, and 0.40x at 1,000 tokens). PyTorch
  gets faster with a causal mask (0.66 to 0.42 ms) and ours doesn't (0.84 to 0.90), because it still computes the
  hidden half. One token of Gated DeltaNet is slower too (0.68x), and no pass helps it.
- **Intel, linear attention against PyTorch (0.56x):** 60% of our time is one matrix multiply that no pass touches.
- **Intel, 1,008 tokens:** 28 ms, against 11 for 1,024. [Sizes](results/sizes.json)
- **Averages hide a lot.** On Intel, sliding window (5.2x) and one token of Gated DeltaNet (2.2x) make up the lead
  over PyTorch on practice programs. PyTorch's built-in attention is slow there with any mask you pass in: 63 ms,
  against 26 without one (timed separately). So sliding window is compared with the written-out version, 38 ms.

**Against tinygrad's own search (BEAM, width 2, one run each).** Ours was faster on 15 of 16. BEAM won on the Gated
DeltaNet token on Intel (0.99 ms against 1.38). It searched for 2 to 5 minutes per program on Intel and 12 to 68
seconds on NVIDIA. A wider search might do better.

**A whole model.** [This example](examples/gpt2_size.py) has the sizes of GPT-2 small with random weights. It reads a
prompt and scores the next token:

| | Plain | Ours | Speedup |
|---|---|---|---|
| Intel, 1,024 tokens | 620 ms | 201 ms | 3.08x |
| Intel, 1,000 tokens | 651 ms | 221 ms | 2.94x |
| NVIDIA, 1,024 tokens | 20.9 ms | 17.2 ms | 1.22x |
| NVIDIA, 1,000 tokens | 101.1 ms | 80.6 ms | 1.25x |

NVIDIA gains little because attention is a small part of the time there. Most goes to the model's other matrix
multiplies, which the passes barely change.

## How it was tested

- **Right answers.** Compared with a 32-bit answer. The error may be at most 1.5 times plain tinygrad's, plus a small
  margin. The tests add small, odd and extreme sizes, and inputs with huge numbers, infinities and NaNs. All 108
  checks per chip passed on practice programs, and all 102 on the new ones. This is testing, not proof.
- **Known difference.** Where plain tinygrad overflows 16 bits or rounds a tiny weight to 0, ours sometimes gives a
  number or infinity where plain gives NaN.
- **New programs.** [held_out.py](held_out.py) has four new attention types and five new sizes. The first ten agents
  could have opened it, because it was in the repo they worked from. Their transcripts show that none did. It was
  moved out before the setup runs and the four rounds. It ran once, after the passes were final. Whoever merged the
  passes (the main Claude Code session) did know what was in it. Grouped-query attention was held out at first, but an
  agent thought of it by itself, so it moved to practice before any held-out run, and two new types were added.
- **Hints.** Each round's agent got a note on where to look. For round 1 it said that small attention kernels avoid
  storing the scores, which is Flash Attention's idea. Round 3 was asked to trim.
- **Timing.** The median of three sets of buffers, with versions taking turns. It turned out late that whichever
  version ran right after plain tinygrad looked up to 10% slower on NVIDIA. That inflated the gains agents saw in
  rounds 1, 3 and 4. All results on this page except the setup table and the handoff were timed again after the fix.
- **Repeat runs.** Practice programs were timed again at the end, three times per chip, with tinygrad's default
  settings. The averages moved from 3.47x to 3.50x over plain tinygrad on Intel and from 3.15x to 3.01x on NVIDIA, and
  against PyTorch from 1.31x to 1.30x and from 0.91x to 0.87x. On NVIDIA, plain tinygrad lands on one of two speeds
  each time it starts, up to 15% apart on some programs, and the first run had mostly caught the slow one. The new
  programs were not run again, so their NVIDIA numbers over plain tinygrad could be too high in the same way. The pass
  tables and the chart over time also come from the first run.
- **Machine.** Core Ultra 7 255HX (its built-in GPU, driver 26.44.40734.8) and RTX 5060 Laptop (driver 617.71), in
  WSL2. tinygrad 0.15.0, PyTorch 2.16.0. The settings and commands are in each file in [results](results/).
- **A bug a fresh install found.** tinygrad saves work on disk without knowing which passes were on, so plain and
  improved kernels could get mixed up. The compiler now turns that cache off, and a test covers it. The repeat runs
  used default settings, and everything else was measured with it off.
- **Tokens.** 859k for the six setup runs and 775k for the four rounds. The first ten agents weren't counted.

To repeat it (`--torch` is a Python that has PyTorch, and `--held-out` runs the new programs):

```
python evaluate.py --chip nvidia --torch path/to/python
python evaluate.py --chip nvidia --torch path/to/python --held-out
python charts.py
```

**Limits.** Two laptop GPUs, attention only, 16-bit numbers for most of the gains, one model as the agent.

## Related work

- **[KCert](https://arxiv.org/abs/2612.18795)** is the closest. Its agents also add reusable compiler passes, tested
  on kernels they didn't see. It covers far more kernels, and its passes are formally proved, which ours are not. Ours
  is a small version for attention that runs on a laptop and uses no search.
- **[Flash Attention](https://arxiv.org/abs/2205.14135)** had the idea behind `one_kernel`: keep scores out of memory
  and carry a running maximum.
- **Agents or search that write compiler rules:** [RuleFlow](https://arxiv.org/abs/2602.09051),
  [Magellan](https://arxiv.org/abs/2601.21096), [PassNet](https://arxiv.org/abs/2605.29357),
  [LPO](https://arxiv.org/abs/2508.16125), [AGEN-Compiler](https://arxiv.org/abs/2612.29913).
- **Agents that write kernels:** [KernelEvolve](https://arxiv.org/abs/2512.23236).
- **[tinygrad](https://github.com/tinygrad/tinygrad)** does most of the compiling here.

The code was written with Claude Code. Apache 2.0 license.
