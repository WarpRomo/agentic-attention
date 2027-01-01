# The passes

Back to the [README](../README.md).

**Machine:** GPUs: the one built into an Intel Core Ultra 7 255HX, and an NVIDIA RTX 5060 Laptop. NPU: the one in the same
Intel chip. Nothing is timed on a CPU.

## From attention to GPU code

| Stage | What happens | Whose |
|---|---|---|
| Attention code | A Python function like the ones in [programs.py](../programs.py) | yours |
| Graph | The whole computation, before it's cut into kernels | tinygrad |
| | `one_kernel`, `skip_masked`, `even_sizes`, `shared_heads`, `recurrent` and `one_token` rewrite it here | **passes** |
| Loops | Each kernel as a few nested loops | tinygrad |
| | `growing_length` simplifies them, `two_halves` replaces some, and `share_reads`, `neighbours` and `intel_matmul` choose how lanes and unrolling cut them up | **passes** |
| Nearly finished code | `block_reads` changes how memory is read, and `share_reads` the order of additions | **passes** |
| OpenCL or PTX | The text the GPU driver compiles | tinygrad |
| Checked and timed | The answer is compared with a 32-bit one, then each version is timed in turn | [measure.py](../measure.py) |

tinygrad itself isn't changed. [compiler.py](../compiler.py) plugs the passes in, in 156 lines.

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

(Variables renamed.) For 64 small heads on the Intel GPU, the step that adds up the rows went from 82 to 3 ms.

## The passes

| Pass | Lines | Chips | What it does | Speedup it adds: Intel GPU | NVIDIA GPU |
|---|---|---|---|---|---|
| [neighbours](../passes/neighbours.py) | 124 | both GPUs | Neighbouring lanes read neighbouring numbers | 2.04x * | 1.05x |
| [intel_matmul](../passes/intel_matmul.py) | 81 | Intel GPU | Matrix multiply for 16 lanes that share what they read | 2.56x * | |
| [block_reads](../passes/block_reads.py) | 78 | Intel GPU | One read serves 16 lanes | 1.17x | |
| [shared_heads](../passes/shared_heads.py) | 34 | both GPUs | Don't compute repeated heads twice | 1.09x | 1.00x |
| [one_kernel](../passes/one_kernel.py) | 409 | NVIDIA GPU | Softmax attention in a single kernel, without the blocks a mask hides | | 1.70x, before round 5 |
| [skip_masked](../passes/skip_masked.py) | 149 | Intel GPU | Skip blocks that the mask hides | 1.26x | |
| [even_sizes](../passes/even_sizes.py) | 161 | both GPUs | Round awkward sizes up | 1.27x | 1.47x |

The speedup is what you lose, on average over the 8 practice programs, by switching that one pass off. \*
`skip_masked` builds on these two, so it goes off with them.

**From the rounds on Qwen3.5-0.8B**, all for NVIDIA. They leave the practice programs' code exactly as it was, so their
gain is for the model, from the version before to the version with the round's change ([five starts
each](EVALUATION.md#the-rounds-on-qwen)):

| Pass | Lines | Round | What it does | Gain |
|---|---|---|---|---|
| [share_reads](../passes/share_reads.py) | 155 | 1, 5 | 32-bit x 16-bit matmuls: lanes split a row, and keep what they read in registers for several rows and up to 16 tokens | reading 2.31x, writing 1.80x, then reading 1.05x |
| [recurrent](../passes/recurrent.py) | 333 | 2 | Gated DeltaNet and similar recurrences in one kernel, with the state in registers across all tokens | reading 4.07x |
| [growing_length](../passes/growing_length.py) | 52 | 3 | Cancels `x // length` and `x % length` when the length is a run-time variable, so other passes can see the loops | reading 1.21x |
| [two_halves](../passes/two_halves.py) | 184 | 6 | Splits 32-bit activations into two 16-bit parts, for the matrix units | reading 1.24x |
| [one_token](../passes/one_token.py) | 101 | 7 | Fuses norms and gates into the next matmul, for fewer launches per written token | writing 1.09x |

**A known fault in `two_halves`.** It scales each token by its largest number, to fit 32-bit numbers into two 16-bit halves.
If that number is enormous and its weights are 0, the others are rounded away and nothing notices. Measured on the RTX 5060,
with 1,024 numbers per token and the weights of the large one set to 0, as the typical error next to the typical answer:

| The large number, next to numbers around 1 | Plain tinygrad | With `two_halves` |
|---|---|---|
| 1e6 | 2.9e-7 | 2.5e-6 |
| 1e9 | 2.9e-7 | 5.2e-4 |
| 1e12 | 2.9e-7 | 0.52 |

Only the ratio counts. So it also happens when the weights skip the ordinary numbers and use ones that are 1e12 times smaller.

**A second fault, found by an agent** ([breaker.py](../breaker.py)). In a product of three factors, like `x * weight * gate`, the
pass may multiply `x * gate` first. If that is too large for 32 bits (above 3.4e38) and the whole product isn't, every
answer is NaN. Seen with `x` around 1e20, `gate` around 1e19 and weights around 1e-3. **On the Intel GPU
`intel_matmul` does the same.** Without that one pass the check is right, and with only that pass it fails.

Both are very unlikely in a real model. Our checks covered neither, and a repair is underway. **To switch a pass off,**
delete its file. For NVIDIA that's `passes/two_halves.py`. For Intel, delete `passes/intel_matmul.py` and
`passes/skip_masked.py` together, because the second one needs the first. Matmuls then get slower.

**A known crash in `recurrent`,** also found by an agent. A program that overwrites a recurrent memory and uses the answers
together with the old memory stops with "cycle detected in assign graph". So does one that overwrites an input between two tokens. Plain tinygrad
runs both. It never gives a wrong answer, and none of the models or programs we time does this. Deleting `passes/recurrent.py` avoids it, and a repair is underway.

### Slower with a KV cache

On the Intel GPU, a step that adds several tokens to a KV cache is much slower with the passes. With about 4,100 tokens in the
cache, room for 8,192 (grouped heads) or 4,096 (separate heads), and 128 numbers per head:

| New tokens | Heads | Plain tinygrad | With the passes |
|---|---|---|---|
| 1 | 32, in groups of 4 | 4.3 ms | 5.5 ms |
| 2 | 32, in groups of 4 | 6.0 ms | 34.2 ms |
| 32 | 32, in groups of 4 | 39.9 ms | 67.9 ms |
| 1 | 32, separate | 4.9 ms | 4.9 ms |
| 2 | 32, separate | 6.5 ms | 60.3 ms |
| 32 | 32, separate | 39.3 ms | 93.4 ms |

- **The cause is `skip_masked`.** Before it skips masked blocks, it looks through the values for infinities and NaN. Here that search
  covers the whole table, also the part that isn't filled yet, with a single team of 16 lanes. It takes 24 of the
  34 ms with grouped heads and 54 of the 61 ms with separate ones, to skip very little.
- **Without that one pass,** the two cases with 2 new tokens take 9.4 and 6.8 ms. To do that, delete `passes/skip_masked.py`.
  Programs with a fixed causal or sliding-window mask then lose what it gains.
- **`shared_heads` costs the rest** with grouped heads.
- **On NVIDIA,** one new token with grouped heads is 1.5 to 1.7 times slower with the passes when a cache for 8,192 tokens is nearly
  full. `shared_heads` is part of it: on its own it makes this case about twice as slow as plain tinygrad, in both starts we
  compared. `neighbours` on its own makes it twice as fast, also in both (1.15 and 1.21 ms, against 2.26 and 2.41). Whether deleting
  `shared_heads` helps isn't settled: that gave 5.75 ms in one start and 1.23 in the other, and 3.33 and 3.77 with all passes.
- **Why no round noticed:** the loop checks the answers of programs with a cache, but times none of them.

These are medians within one start. The cases with 2 new tokens were repeated in a second start, and NVIDIA's nearly full
cache in three, with the same outcome.

### Not a fault

**We first listed this as a fault:** when all numbers of a token share a large offset and the answer is a small
difference between two of them, the pass is less exact than plain tinygrad. At an offset of 1e6 it was off by 0.06, where plain
tinygrad was exact. That is half a unit of rounding of the products, which are about 1e6. Plain 32-bit math is only exact
there because each row just subtracts two numbers. With ordinary weights and the same offset, a plain 32-bit sum is itself off
by up to 0.86.

### Passes for the Intel NPU

The NPU has no kernels to change, so these passes rewrite the graph before Intel's
compiler gets it:

| Pass | Lines | What it does | Gain |
|---|---|---|---|
| [small_changes](../passes/small_changes.py) | 306 | Gated DeltaNet: keeps the old state and a short list of changes, in place of rewriting the state for every token | Qwen layer, 16 tokens: 1.44x alone. Our own program: 1.63x |
| [whole_steps](../passes/whole_steps.py) | 93 | Sigmoid as one of OpenVINO's operations, and the size of a row with its abs and divide, in place of chains of small steps | Qwen layer, 16 tokens: 1.15x alone, 1.92x with both |

**Changed in four later rounds**, with the gain the loop measured for each
([the rounds](EVALUATION.md#four-more-rounds)):

- **`recurrent`** updates the state in place, also for a single token (writing 1.13x). And it walks through the tokens in
  a real loop, where it used to write the code out once per token (reading 1,024 tokens 1.19x).
- **`neighbours`** lets a team of lanes share a row whose length is only known at run time, like the remembered keys.
  tinygrad gave each such row to one lane (writing 1.05x).
- **`two_halves`** leaves fewer than 64 tokens to `share_reads` (reading 120 tokens 1.11x, together with the change above).

**Why `recurrent` helped so much.** For every few tokens, tinygrad started a new kernel that worked out the state again
from the first token. That made the work grow with the square of the chunk size, and chunks of 32 or more didn't compile
in two minutes. One kernel that walks through the tokens does each update once. About 1.8x of its gain is at 16 tokens at
once, and the rest is from larger chunks.

**There are two kinds.** In the first table, the first four are rules about loops and reads, and know little or nothing
about attention. The last three recognise attention. `one_kernel` in particular swaps in a whole kernel design, much like a
hand-written [Flash Attention](https://arxiv.org/abs/2205.14135), so it isn't a general rule at all.

| Average over plain tinygrad | Lines | Intel GPU, practice | Intel GPU, new | NVIDIA GPU, practice | NVIDIA GPU, new |
|---|---|---|---|---|---|
| Loop rules only | 282 | 2.73x | 2.20x | 1.94x | 1.48x |
| All passes | 899 | 3.40x | 2.29x | 3.12x | 2.07x |

This table and the speedups in the first one come from the first run, before the ten starts, the Qwen rounds and round 5.

On Intel the loop rules do nearly all the work on the new programs. On NVIDIA the big kernel matters.

**What carries over**

| Trick | To other attention types | To the other chip |
|---|---|---|
| Neighbouring lanes | Yes, most types | Yes. A bigger win on Intel, where it helps most softmax steps |
| Undo repeated heads | No, only grouped-query | Yes on Intel (1.95x there). On NVIDIA `one_kernel` now covers the normal case |
| 16-lane matrix multiply, block reads | Yes, nearly all | No, they need Intel's own instructions |
| One kernel | Yes, all softmax types, even new ones | Not tried |
| Skip masked blocks | Only masked types | Yes. On NVIDIA `one_kernel` does it since round 5 |
| Even sizes | Yes, but only at awkward sizes | Yes |
| *Any of them* | One token of Gated DeltaNet: no (0.99x to 1.07x) | |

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
related work](#related-work)

## Related work

- **[KCert](https://arxiv.org/abs/2612.18795)** is the closest. Its agents also add reusable compiler passes, tested
  on kernels they didn't see. It covers far more kernels, and its passes are formally proved, which ours are not. Ours
  is for attention only, runs on a laptop and uses no search.
- **[Flash Attention](https://arxiv.org/abs/2205.14135)** had the idea behind `one_kernel`: keep scores out of memory
  and carry a running maximum.
- **Agents or search that write compiler rules:** [RuleFlow](https://arxiv.org/abs/2602.09051),
  [Magellan](https://arxiv.org/abs/2601.21096), [PassNet](https://arxiv.org/abs/2605.29357),
  [LPO](https://arxiv.org/abs/2508.16125), [AGEN-Compiler](https://arxiv.org/abs/2612.29913).
- **[KernelAgent](https://github.com/meta-pytorch/KernelAgent)** loops agents over a Triton kernel's source with
  hardware counters and timings, and gives back a better kernel. Ours loops over the compiler's passes and gives back
  a better compiler.
- **[TLX Agent](https://facebookexperimental.github.io/triton/website/tlx-agent.html)** does the same for Triton and
  TLX kernels, on NVIDIA and AMD. Its tuning mode turns search results into rules that choose a kernel's settings.
  Changes to the compiler are passed to a person.
- **Agents that write kernels:** [KernelEvolve](https://arxiv.org/abs/2512.23236).
- **[tinygrad](https://github.com/tinygrad/tinygrad)** does most of the compiling here.
