# PyTorch

Back to the [README](../README.md).

The same kind of passes, for PyTorch's own compiler. There is one pass, `skip_hidden`. It was written directly with
Claude Code, and no agent in the loop worked on it.

## Use it on your own model

With this repo's folder on the Python path:

```python
from pytorch.compiler import compile

model = compile(model)      # instead of torch.compile(model)
```

It takes the same settings as `torch.compile`. To see which passes changed the last program, print
`pytorch.compiler.fired`. An empty list means that you got plain `torch.compile`.

**You need** an NVIDIA GPU, Linux or WSL, and PyTorch. Tested with PyTorch 2.16.0 for CUDA 13.2 on an RTX 5060 laptop GPU.
Another version may not work: passes use `pre_grad_custom_pass`, a setting inside PyTorch's compiler, and a private field,
`_param_name_to_source`, for tables that a pass adds.

## What the pass does

With a sliding window, each token only looks at the last few hundred. Ordinary code still works out every score and
then hides most of them. If the mask only depends on sizes, the pass works it out while compiling. Then it picks a kernel
that skips what is hidden:

- **a plain causal mask:** PyTorch's built-in attention, told that it's causal
- **any other mask:** [FlexAttention](https://pytorch.org/blog/flexattention/), which skips hidden blocks of 128 by 128

**The fast kernels are PyTorch's.** Calling them yourself is a bit faster still. The pass does it for code that
wasn't written for them.

**What it leaves alone:**

- masks that come in as an input, depend on the data, or are changed in place
- masks that differ per head or per text in a batch, and masks made of numbers that are added to the scores
- masks that hide less than a quarter of the blocks, or hide everything from some token
- attention written in a way it doesn't recognise, other number types than 16 and 32 bits, and fewer than 16 numbers
  per head (except with a plain causal mask)
- training: if anything needs a gradient, no pass runs

## Checks

Each answer is compared with the same program without the pass, and with a more exact one. The 582 checks cover masks
written in different ways, odd sizes, infinities and NaNs, a small model, and 250 random programs. All are right. The pass
changes 84 of them, and the others show that it stays out of the way.

```
python pytorch/checks.py --random 250 --seed 9000
```

**Two known differences:**

- **Very large scores.** In 16 bits, a score over 65,504 becomes infinity, and then ordinary code often gives NaN. PyTorch's
  fast kernels work scores out in 32 bits, so with the pass the answer can be a number there, close to the exact one. In
  182 cases with large numbers, the pass never gave infinity or NaN where `torch.compile` got a right number, and in 45 it
  gave fewer of them.
- **Several infinities.** If the same number of `v` is infinite in several tokens, and a query sees some of those and not
  others, the answer can be infinity where ordinary code gives NaN.

## Speed

**A small model with a sliding window.** Six layers, 4,096 tokens, each seeing the last 256. The weights are random.
`python pytorch/example.py`:

| | ms |
|---|---|
| As it is | 41.5 |
| `torch.compile` | 33.1 |
| **`torch.compile` with the pass** | **13.4** |

**Single programs,** in ms. These are the ones that the pass changes:

| Program | As it is | `torch.compile` | With the pass | Fast kernel by hand |
|---|---|---|---|---|
| causal | 2.73 | 1.29 | **0.46** | 0.41 |
| causal-1000-tokens | 3.21 | 1.40 | **0.48** | 0.43 |
| sliding-window | 5.15 | 1.93 | **0.21** | 0.19 |
| sliding-window-given | 1.32 | 1.22 | **0.20** | 0.17 |
| packed | 5.06 | 1.95 | **0.15** | 0.13 |
| padded | 0.90 | 0.88 | **0.30** | 0.24 |
| causal-short | 1.66 | 0.73 | **0.29** | 0.25 |

That is 4.6x as fast as `torch.compile` on average, and 9 to 28% slower than calling PyTorch's fast kernel by hand. The
difference is extra work: skipping hidden tokens also skips their NaNs and infinities, and the pass puts those back.

The other 15 programs hide nothing or hide it in a way that this pass doesn't handle, such as sigmoid attention with a mask.
Their times stay within 1% of `torch.compile`.

Medians of [three starts](../results/pytorch-pass.json), with `python pytorch/measure.py` and `--held-out`. We wrote the pass
and all of these programs ourselves, so this isn't a blind test.

## Related work

- **[FlexAttention](https://arxiv.org/abs/2412.05496)** is the kernel that this pass calls. You describe a mask in a small
  function, and it skips blocks.
- **[Flashlight](https://arxiv.org/abs/2511.02043)** (MLSys 2026) is the closest that we found. It turns ordinary attention code, also with
  a mask, into one fused kernel of its own. Its paper says that it doesn't skip hidden blocks.
- **[Transformers](https://github.com/huggingface/transformers)** makes FlexAttention's block masks itself when you pick
  FlexAttention for one of its models.
- **[TorchTitan's graph trainer](https://github.com/pytorch/torchtitan/tree/main/torchtitan/experiments/graph_trainer)** from
  Meta also has agents that write passes for PyTorch programs, for training on large GPUs. A change there has to give
  the same numbers as plain PyTorch, bit for bit.
