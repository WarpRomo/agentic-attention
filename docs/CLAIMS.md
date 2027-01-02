# Claims and their evidence

Back to the [README](../README.md). Each main claim, what it rests on, and what would prove it wrong.

**How sure:**

- **Strong:** at least five fresh starts, the spread is clear of 1x, and the comparison is the best alternative that we know of.
- **Partial:** something of that is missing. The table says what.
- **Example:** it happened, but too few times to say how often it would.

We wrote all programs here ourselves. Qwen3.5-0.8B is the only model by others. So the speeds show what the passes do for these
programs, not for attention in general. Ranges in brackets are the lowest and highest start.

## Speed

| Claim | Evidence | How sure | What would prove it wrong |
|---|---|---|---|
| **PyTorch, sigmoid attention:** faster than `torch.compile` on 5 programs, 1.3x to 3.1x. Against the fastest kind of `max-autotune`, slower on two (0.69x, 0.91x) and faster on three (1.33x to 1.47x) | [Five starts](../results/pytorch-autotune.json). Against triton-sigmoid, a kernel made by hand, 1.42x on one program and about even on three (0.97x to 1.05x) | Partial: about even with a kernel made by hand on three programs, and FlashSigmoid wasn't compared | A way to get the same answer faster in PyTorch |
| **PyTorch, vision transformers:** 1.05x to 1.74x over `torch.compile` and 1.02x to 1.31x over the fastest kind of `max-autotune`, on 5 programs | Same file | Partial: random weights. In one trial on another small vision transformer, `max-autotune` was faster than our passes | The same models with real weights at 1x or less |
| **PyTorch, masks:** 4.4x over `torch.compile` and 3.8x over the fastest kind of `max-autotune` on the same code, on average. Against the fast kernels called by hand, 0.65x to 0.88x | Same file, 7 programs. Against the kernels by hand, all starts are below 1x | Strong for these programs on this chip | |
| **JAX on NVIDIA:** causal masks 1.13x to 1.20x over cuDNN by hand, and a sliding window 0.70x. `cosine`, 1.39x, is only over `jax.jit` | [Three starts](../results/jax.json). Causal 1.11x to 1.24x, sliding window 0.70x to 0.75x | Partial: three starts. The gain is from turning data less, which a person can also do by hand | A call by hand that needs no turning |
| **JAX on a CPU:** causal 1.37x and sliding window 4.1x over `jax.jit` | Same file. 1.36x to 1.39x and 4.02x to 4.20x | Partial: three starts. No other CPU library was compared | |
| **tinygrad, Qwen3.5-0.8B on an RTX 5060:** reading 1,024 tokens is 14.7x as fast as in plain tinygrad, and llama.cpp is 3.3x as fast as ours | [Five starts](../results/qwen-repaired.json), real weights | Strong. llama.cpp was measured in an earlier run | |
| **tinygrad, 9 programs kept from the agents:** 2.34x over plain tinygrad on the Intel GPU (2.31 to 2.35) and 2.09x on NVIDIA (2.07 to 2.09) | [Ten starts](../results/repeat-held-out.json) | Strong against plain tinygrad, which is a weak comparison. Against PyTorch at its best, without `max-autotune`, it's 0.65x on NVIDIA. On Intel, PyTorch at its best wasn't measured | |
| **Intel NPU, 16 tokens of Qwen3.5-0.8B:** 1.72x over the same graph without our passes | [Three starts](../results/npu-qwen-starts.json), 274 to 281 ms and 155 to 162 ms | Partial: three starts, time on the chip only, and not compared with Intel's own way to run the model | OpenVINO's own version of the model at 162 ms or less |
| **Intel NPU, one token of Qwen:** about the same | Same file. In one of three starts the passes were slower | Partial | |

## Right answers

| Claim | Evidence | How sure | What would prove it wrong |
|---|---|---|---|
| **The passes keep answers right** | [PyTorch](PYTORCH.md#checks) 2,116 checks with one wrong ([a limit](PYTORCH.md#what-the-passes-support)), [JAX](JAX.md#checks) 775 on each chip, [tinygrad](EVALUATION.md#how-it-was-tested) 540 on NVIDIA and 542 on Intel | Partial: tested, not proved. Agents that [try to break a pass](LOOP.md#agents-that-look-for-wrong-answers) find cases that the checks don't have. What isn't supported: [PyTorch](PYTORCH.md#what-the-passes-support), [JAX](JAX.md#limits) | One wrong answer in a program outside the limits |
| **The checks catch mistakes** | 14 faults planted in the tinygrad passes: 9 caught at first, all 14 after we extended the checks | Partial: we made those faults and then extended the checks for them, so 14 of 14 says little about new ones. Not done for PyTorch, JAX and the NPU | A planted fault that gets through |

## The agents and the loop

| Claim | Evidence | How sure | What would prove it wrong |
|---|---|---|---|
| **An agent in this loop can write passes that pass the checks and are faster** | 37 rounds with a log in [results](../results), each on a different task or state. 31 ended with an accepted change, some of them repairs or shorter code. 4 older rounds have no such log | Example: every round ran once, with one coding agent. So 31 of 37 isn't a success rate. [Some accepted passes](LOOP.md#faults-in-accepted-passes) were repaired later, and one was withdrawn | |
| **Passes also help programs that the loop's agents didn't get** | The held-out programs in the tables above. Most are new sizes or variants of kinds that the agent did see | Partial: we chose them, and the Claude Code session that wrote or repaired some passes knew them | Models that other people wrote, where no pass matches |
| **Lessons from earlier rounds help the next agent** | [Two runs](EVALUATION.md#comparing-agent-setups) per setup: 1.76x and 1.73x with lessons, 1.40x twice without | Example: two runs each | |
| **Feedback after a failed try helps** | The same six runs: 1.40x with it and 1.39x and 1.40x without | Not shown | |
| **No accepted pass recognises a check or a program** | We read every accepted change, and search the logs that we have for hidden files | Partial: passes run in the same process as the checks | |
