# An Intel NPU

Back to the [README](../README.md). How to run it is in [SETUP.md](SETUP.md#intel-npu-optional), and what each pass does in
[PASSES.md](PASSES.md#passes-for-the-intel-npu).

Agents improved the graph that Intel's compiler, OpenVINO, gets for the NPU of a Core Ultra 7 255HX.

- **Result:** 16 tokens of Qwen3.5-0.8B run 1.72x faster on the chip, and softmax attention 1.3x to 1.6x faster.
- **Limits:** all times compare the NPU with itself, not with OpenVINO's own version of the model. One token gains little. Copying the model's memory
  between steps makes 16 tokens take about 0.7 s in practice.
- **Withdrawn:** a first softmax pass, because it lost accuracy with many keys.

## Seven rounds on small programs

Four rounds and three repairs on the NPU of a Core Ultra 7 255HX, on [five programs](../npu.py) small enough for it. One pass was kept.
All times compare the NPU with itself, running plain tinygrad's graph through OpenVINO 2026.5.1. Medians of five fresh
starts, in ms ([all starts](../results/npu-starts.json)):

| | Plain | With `small_changes`, kept | Also with `native_softmax`, withdrawn |
|---|---|---|---|
| Gated DeltaNet, 16 tokens | 10.32 | 6.32 (1.63x) | 6.32 |
| Gated DeltaNet, one token | 0.60 | 0.60 | 0.60 |
| Softmax attention, 1,024 tokens | 18.15 | 18.13 | 9.70 |
| The same, causal | 21.55 | 21.53 | 14.19 |
| Linear attention, 1,024 tokens | 2.71 | 2.70 | 2.22 |
| *Average speedup* | | *1.10x* | *1.41x* |

- **Why `small_changes` is faster.** The memory is a table that each token fades and adds a column times a row to. Plain
  tinygrad goes through the whole table several times per token. The pass keeps the old table and a short list of
  changes, reads the old table for all tokens in one matrix multiply, and writes the new one once.
- **Held out.** On three other sizes of Gated DeltaNet it is 1.66x to 1.68x faster (one start each). Kimi Delta
  Attention and Retention don't match and stay the same.
- **On the GPUs.** The same trick makes four sizes of Gated DeltaNet 1.8x to 2.3x faster on the Intel GPU, where no pass
  did that yet. It adds little on NVIDIA, where `recurrent` already does the work. This is one start with the copy
  described below. The pass isn't switched on for the GPUs.
- **Why `native_softmax` was withdrawn.** It gave each softmax to OpenVINO as one operation in place of seven. The NPU's softmax returns 0 for every weight
  below 6.1e-5 (2 ** -14, the smallest normal 16-bit number), and tinygrad's seven steps keep them. Many weights are that small when there are many keys: on a held-out
  program with 2,048 keys, the error was 1.2%, against 0.07% without the pass. There is a check for that now, and the pass fails it.

| Round | What came of it | Tries | Minutes | Tokens: as reported | New in the agent's log |
|---|---|---|---|---|---|
| 1 | `small_changes` accepted | 1 | 11 | 192,659 | 233,889 |
| 2 | Nothing | 3 | 105 | 160,680 | 164,157 |
| 3 | `native_softmax` accepted, later withdrawn | 2 | 29 | 137,690 | 151,781 |
| 4 | Nothing | 2 | 17 | 178,243 | 221,469 |
| Repair 1 | Nothing: wrong answers | 3 | 22 | 193,915 | 259,691 |
| Repair 2 | Nothing: right, but judged too slow | 3 | 28 | 178,283 | 190,174 |
| Repair 3 | Both passes repaired and accepted | 1 | 14 | 142,023 | 295,316 |

Minutes include waiting between steps. Logs: [the four rounds](../results/npu.json), [the
repairs](../results/npu-repair.json).

- **Steps outside the loop:** ten, on the loop and its checks, and the decision to withdraw `native_softmax`. No pass was written or fixed there.
  [What was changed in the loop](LOOP.md#what-was-changed-in-the-loop)
- **Two rounds don't count as without gain** for the rule that stops a run: round 2, whose agent couldn't use OpenVINO's own operations, and repair 2, which was compared
  with the speed of wrong passes.
- **Right answers.** 742 checks on the NPU, 500 of them random programs: none is wrong because of the pass. The NPU gets
  81 wrong with or without it, 73 of them with extreme numbers, and 20 can't be translated. A copy of
  the pass that uses none of OpenVINO's own operations was also checked on both GPUs, where the full checks can run:
  460 of 460 on each, held-out programs included.

## Softmax attention again, with questions

One round and one repair. The pass [softmax_trips](../passes/softmax_trips.py) came out of it. Medians of five fresh starts, 1,024
tokens, in ms:

| | Plain | With the pass | |
|---|---|---|---|
| Softmax, no mask | 16.6 | 11.3 | 1.46x |
| Softmax, causal | 20.0 | 15.2 | 1.31x |
| Softmax, grouped-query | 17.6 | 10.9 | 1.56x |

- **Why it's faster.** The table of scores doesn't fit in the NPU's own memory. Plain tinygrad's softmax goes over it about six times,
  the pass fewer times. Plain is tinygrad's softmax in separate steps, not Intel's own.
- **Why it keeps small weights.** Intel's softmax loses weights below 2 ** -14. The pass gives it half the scores and squares the
  result, so far smaller weights survive.
- **Right answers.** 527 checks on the NPU, 250 of them random programs: none is wrong because of the pass.
- **Held out** (one start each). It took effect in five programs: 1.34x with 768 tokens, 2.12x for grouped-query with 1,000
  tokens, 1.21x for causal with wide heads, 1.32x for a sliding window and 1.09x for causal with 512 tokens. In five others
  it changed nothing. Cosine attention didn't finish compiling, and ALiBi can't be translated for the NPU.
- **Where it does nothing:** more than 1,024 keys, fewer than twice as many keys as numbers per value
  (untuned), and one head with an added mask, where Intel's compiler stops with an error.

| Round | What came of it | Tries | Tokens: as reported | New in the agent's log |
|---|---|---|---|---|
| 1 | `softmax_trips` accepted | 3 | 187,697 | 680,071 |
| Repair | The error fixed by leaving those programs alone | 3 | 157,621 | 596,277 |

[What the agent's questions did](LOOP.md#npu-softmax-with-questions)

## Four rounds on a layer of Qwen

`small_changes` made our own Gated DeltaNet faster and did nothing in Qwen3.5-0.8B, because the model divides rows by their
size in another way. So the next four rounds had one of its layers as their target, reading 16 tokens or 1. Medians of five
fresh starts for the layers and three for the whole model, in ms ([all starts](../results/npu-qwen-starts.json)):

| | Plain | Only `small_changes` | Only `whole_steps` | Both |
|---|---|---|---|---|
| One layer, 16 tokens | 13.01 | 9.02 (1.44x) | 11.31 (1.15x) | 6.77 (1.92x) |
| One layer, 1 token | 2.90 | 2.88 | 2.60 (1.12x) | 2.60 (1.11x) |
| All of Qwen, 16 tokens | 277.5 | | | 161.5 (1.72x) |
| All of Qwen, 1 token | 81.9 | | | 77.4 (1.06x) |

- **One token gains little.** The whole model's three starts for it range from 75.3 to 84.4 ms without the passes and from
  75.0 to 77.9 with them, and in one start the passes were slower.
- **Why it's faster.** `small_changes` now also recognizes rows divided the way language models do it. `whole_steps` finds
  the size of a row in about 9 steps instead of 15. Part of that gain is over [npu.py](../npu.py) and not over tinygrad:
  its translation wrote abs as six steps.
- **Held out** (one start each). The same layer with 8, 12 and 24 tokens is 1.60x, 1.78x and 2.04x faster. With
  Qwen3.5-4B's sizes it's 1.89x with 16 tokens and 1.09x with 1. Three other sizes of Gated DeltaNet are 1.64x to 1.66x.
  Attention with a sigmoid in place of softmax is 5.1x, from `whole_steps`: 23.7 to 4.6 ms. Kimi Delta Attention, Retention,
  a short causal program and a larger token of Gated DeltaNet stay the same.
- **Right answers.** 289 checks: 261 right with the passes, 27 wrong with or without them, 26 of those with extreme numbers.
  48 more can't be translated. The last one, a tiny layer with one token, failed: it was off by 0.028 at worst, against 0.004. With 8 new inputs, the passes were
  typically a little closer than plain tinygrad. We then changed the rule: a layer that fails by rounding alone is judged on 16 new inputs together.
- **Two hand-ins that the older, stricter rule had sent back** stay rejected: on 8 new inputs each, both were 2 to 7 times further off at worst than plain tinygrad.

| Round | What came of it | Tries | Tokens: as reported | New in the agent's log |
|---|---|---|---|---|
| 1 | `small_changes` recognizes Qwen, and a pass for sigmoid | 1 | 202,867 | 550,563 |
| 2 | A pass for the size of a row | 2 | 190,478 | 531,676 |
| 3 | Nothing faster. Two passes merged, 23 lines shorter | 3 | 229,762 | 1,158,097 |
| 4 | Nothing | 3 | 190,910 | 723,022 |

[Log of the run](../results/npu-qwen.json). Three of nine hand-ins were accepted.

- **Fewer steps didn't mean less time.** Round 3 removed over 100 small steps, by its agent's count, and gained nothing. With fewer still it was 0.91x.
- **Steps outside the loop:** three, in the log. Two hand-ins were judged again after the loop itself had crashed. No pass was written or fixed there.

## A language model on the NPU

[npu_lm.py](../npu_lm.py) runs a model one step at a time, each layer as its own program. Token vectors are looked up
outside the NPU. Qwen3.5-0.8B with its real weights read 200 tokens of text, one at a time. The
reference is tinygrad on the RTX 5060:

| | tinygrad | Intel NPU, with the passes |
|---|---|---|
| Same likeliest next token | | 195 of 200 |
| Loss | 2.5227 | 2.5316 |
| Typical error of the scores | | 3.3% (median), 10.6% (worst) |

- **One text,** and slow in practice. Reading takes about 0.7 s per 16 tokens, because the memories go back and forth through files between steps. Preparing the
  programs takes a few minutes.
- **The passes don't cost accuracy here.** Without them it's 193 of 200, a loss of 2.5367, and 3.3% and 10.4%. In a shorter
  text read 16 tokens at a time, the typical error goes from 1.6% to 0.3% after 16 tokens and from 3.6% to 0.6% after 48.
- **Most of the error is from Gated DeltaNet.** With the right input, a softmax attention layer is within 0.1% and a
  Gated DeltaNet layer 0.1% to 2.5% off. The likely reason is that many small numbers in its tables round to 0 in 16
  bits.
- **What [npu_lm.py](../npu_lm.py) works around:** the NPU works in 16 bits, where the square of anything under about 0.0002 is 0. So it divides by the largest number
  before it works out the size of a row. And it keeps rows of a table apart, because OpenVINO's compiler can add two joined tables to a wrong sum.

```
python npu_lm.py qwen3.5-0.8b --weights Qwen3.5-0.8B-BF16.gguf --context 256 --text 200 --passes
```
