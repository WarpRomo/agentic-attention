# PyTorch

Back to the [README](../README.md).

The same kind of passes, for PyTorch's own compiler, and the same agent loop. There are four:

- **`skip_hidden`** skips what a mask hides, in attention with a softmax. It was written directly with Claude Code, not in
  the loop.
- **`fuse_sigmoid`** does attention with a sigmoid in one kernel. An agent in the loop wrote it ([the
  round](LOOP.md#the-first-round-in-pytorch-on-sigmoid-attention)).
- **`fuse_linear`** and **`trim_attention`** save padding and trips to memory in vision transformers and other short inputs. An
  agent wrote these two as well ([the round](LOOP.md#a-round-on-vision-transformers-in-pytorch)).

## Use it on your own model

With this repo's folder on the Python path:

```python
from pytorch.compiler import compile

model = compile(model)      # instead of torch.compile(model)
```

It takes the settings of `torch.compile`. To see which passes changed the last program, print
`pytorch.compiler.fired`. An empty list means that you got plain `torch.compile`.

**You need** an NVIDIA GPU, Linux or WSL, and PyTorch. Tested with PyTorch 2.16.0 for CUDA 13.2 on an RTX 5060 laptop GPU.
Another version may not work: passes use `pre_grad_custom_pass`, a setting inside PyTorch's compiler, and a private field,
`_param_name_to_source`, for tables that a pass adds.

## What the passes do

### `skip_hidden`

With a sliding window, each token only looks at the last few hundred. Ordinary code still works out every score and
then hides most of them. If the mask only depends on sizes, the pass works it out while compiling. Then it picks a kernel
that skips what is hidden:

- **a plain causal mask:** PyTorch's built-in attention, told that it's causal (ordinary code in 32 bits goes to FlexAttention)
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

### `fuse_sigmoid`

Some models use a sigmoid in place of the softmax. `torch.compile` runs that as three kernels, and between them every score goes to
memory and back. That takes longer than the math. With a sigmoid, a score doesn't depend on the others, so this pass does all three
steps in one kernel, one small tile of scores at a time. With a causal mask, a sliding window or separate texts, it only
visits the keys that a token can see.

The kernel is its own, written in Triton. It recognises the usual ways to write the sigmoid, also with a scale and a shift per head.

**What it leaves alone:** 32-bit numbers, more than 256 numbers per token and head, masks with gaps or that come in as an input, and
training.

### `fuse_linear` and `trim_attention`

In a vision transformer, big matrix multiplies take most of the time, and NVIDIA's library already runs them about as fast as the
chip can. These two passes save the work around them:

- **Less padding.** The library works on 64 rows at a time, and PyTorch's built-in attention on 128 tokens. An image of 197
  tokens costs as much as 256. Our kernels use a smaller tile for what is left over.
- **Fewer trips to memory.** `fuse_linear` adds the bias and does the GELU or ReLU while the numbers are still in registers. It
  rounds wherever PyTorch rounds.

**What they leave alone:** 32-bit numbers, multiplies with nothing to fuse and no padding to save, attention with a mask or where
padding costs less than 20%, a scale of zero or less, and training.

## Checks

Each answer is compared with the same program without the passes, and with a more exact one. The 2,028 checks cover masks
written in different ways, odd sizes, infinities and NaNs, small models, and 250 random programs. All but one are right, and that one is the first
[known fault](#known-faults). `skip_hidden` changes 125 of them, `fuse_sigmoid` 275, `fuse_linear` 320 and `trim_attention` 290.

```
python pytorch/checks.py --random 250 --seed 80000
```

### Known faults

- **`skip_hidden` can give NaN when many keys are infinite.** A causal mask goes to PyTorch's built-in attention. Its fast kernel works in blocks of 128
  keys, and gives NaN if all scores of a block are minus infinity. Ordinary code gives a number there. It needs at least 128 infinite keys in a row.
- **`skip_hidden` can give a wrong answer if `q` or `k` is changed in place** between the scores and the multiply with `v`. The pass then reads the changed one.
- **`skip_hidden` can miss a change to a mask** if the mask isn't the first input of the step that changes it, as in `torch.logical_or(a, b, out=mask)`.
- **`skip_hidden` can give 32 bits under autocast** where ordinary code gives 16.
- **`fuse_linear` crashes under `vmap`,** for example in `torch.vmap(lambda s: (x @ w) * s)(scales)` in 16 bits.
- **This list isn't complete.** Agents wrote programs against what `skip_hidden`, `fuse_linear` and `trim_attention` rely on, and more of them gave wrong
  answers or crashed. We're sorting them, and each will be listed here or repaired.
- **A second length switches passes off.** PyTorch then compiles for any length, and `fuse_linear` and `trim_attention` do nothing. The answers stay
  right. With `dynamic=False` the passes work for each length.
- **`trim_attention` misses many models.** It skips built-in attention that is called with any setting by name, even `dropout_p=0.0`.

Two reviewing agents read the code on January 1, 2027, and found more faults, in programs that the checks didn't have:

- **Writes that the passes missed.** PyTorch can change a tensor in many ways, such as `inplace=True`, `out=` or `x.__iadd__(1)`. In `fuse_linear`,
  `fuse_sigmoid` and most masks of `skip_hidden`, a change at the wrong moment gave wrong answers. Each step is now tried out, and PyTorch's operators say what they change.
- **The type of the answer** under autocast, in `trim_attention`.
- **A bias of an unusual shape** in `fuse_linear`, and **code that counts on the order in memory** after `trim_attention`.

These are repaired, and there are checks for each. The faults of `skip_hidden` in the first list aren't.

**Three known differences:**

- **Very large scores.** In 16 bits, a score over 65,504 becomes infinity, and then ordinary code often gives NaN. PyTorch's
  fast kernels work scores out in 32 bits, so with the pass the answer can be a number there, close to the exact one. In
  182 cases with large numbers, the pass never gave infinity or NaN where `torch.compile` got a right number, and in 45 it
  gave fewer of them.
- **Several infinities.** If the same number of `v` is infinite in several tokens, and a query sees some of those and not
  others, the answer can be infinity where ordinary code gives NaN.
- **Matrix multiplies near the limit of 16 bits.** With few rows, NVIDIA's library can give NaN for an answer that fits. `fuse_linear`
  gives the number. There the checks compare with the same steps done exactly.

## Speed

**A small model with a sliding window.** Six layers, 4,096 tokens, each seeing the last 256. The weights are random.
`python pytorch/example.py`:

| | ms |
|---|---|
| As it is | 41.3 |
| `torch.compile` | 32.8 |
| **`torch.compile` with the passes** | **13.0** |

**Against `max-autotune`.** This is PyTorch's slow mode, which times many kernels while it compiles. It was faster than our pass on two programs,
`sigmoid` and `sigmoid-odd-size`, and slower on the other 15. We timed four kinds of it:

- **As shipped,** it turns on CUDA graphs, which copy the inputs in every run. It was slower than `torch.compile` on all 17 programs.
- **Without CUDA graphs.**
- **With all kernels,** with and without CUDA graphs. On a GPU with fewer than 68 cores, such as ours, PyTorch leaves its own matmul kernels out. `max_autotune_gemm_min_sms=1`
  brings them back. With CUDA graphs, this kind was the fastest on no program in the first start, so it wasn't timed again.

"Its fastest kind" is picked per program, by the medians: all kernels without CUDA graphs on 16 programs, and the same without all kernels on `padded`, where
both are level. Running our
passes and the fastest kind together was at most 6% faster than our passes alone. Times are medians in ms. "Against the fastest kind"
is the median of the speedups within each start. Compile time is the first call, and with our passes it's longer than `torch.compile`'s on almost all programs.

**Masks,** changed by `skip_hidden`. "By hand" is PyTorch's own fast kernel, called in the fastest way we found:

| Program | As it is | `torch.compile` | `max-autotune`, as shipped | its fastest kind | By hand | **With the pass** | Against the fastest kind | Compile: `torch.compile` / that kind / ours |
|---|---|---|---|---|---|---|---|---|
| causal | 3.01 | 1.40 | 1.54 | 1.05 | 0.41 | **0.47** | 2.24x | 0.5 / 5.6 / 0.9 s |
| causal-1000-tokens | 3.19 | 1.37 | 1.48 | 1.10 | 0.43 | **0.49** | 2.19x | 0.4 / 5.5 / 0.9 s |
| causal-short | 1.68 | 0.73 | 0.90 | 0.60 | 0.25 | **0.31** | 1.97x | 0.4 / 5.5 / 0.9 s |
| packed | 5.21 | 1.95 | 2.04 | 1.74 | 0.11 | **0.17** | 10.15x | 0.7 / 8.0 / 1.1 s |
| padded | 0.96 | 0.90 | 1.11 | 0.90 | 0.22 | **0.33** | 2.76x | 0.2 / 0.4 / 1.4 s |
| sliding-window | 5.20 | 1.95 | 2.00 | 1.65 | 0.17 | **0.22** | 7.58x | 0.6 / 7.5 / 1.1 s |
| sliding-window-given | 1.33 | 1.23 | 1.32 | 1.23 | 0.17 | **0.20** | 6.09x | 0.2 / 0.4 / 1.0 s |

On average that is 4.4x as fast as `torch.compile` (2.4x to 11.7x). Against PyTorch's fast kernel called by hand it's 0.65x to 0.88x, so slower on all seven. Skipping hidden tokens also skips their
NaNs and infinities, and the pass puts those back, which is extra work.

**Sigmoid attention,** changed by `fuse_sigmoid`. PyTorch has no fast kernel for it. "By hand" is
[triton-sigmoid](https://pypi.org/project/triton-sigmoid/) 0.1.2, a package that anyone can install, with its kernel called directly so that it copies nothing. It can't run the odd size.
Against it, our pass is 1.42x as fast on `sigmoid-causal` and about even on the other three (0.97x, 1.03x and 1.05x).
We didn't compare with Apple's [FlashSigmoid](https://arxiv.org/abs/2409.04431). The loop's agent didn't get `sigmoid-long` and `sigmoid-odd-size`:

| Program | As it is | `torch.compile` | `max-autotune`, as shipped | its fastest kind | By hand | **With the pass** | Against the fastest kind | Compile: `torch.compile` / that kind / ours |
|---|---|---|---|---|---|---|---|---|
| sigmoid | 2.46 | 1.41 | 1.60 | 0.66 | 0.71 | **0.74** | 0.91x | 0.3 / 5.7 / 0.6 s |
| sigmoid-causal | 3.15 | 1.39 | 1.56 | 0.65 | 0.70 | **0.49** | 1.33x | 0.3 / 5.7 / 0.8 s |
| sigmoid-long | 4.37 | 2.26 | 2.34 | 1.02 | 0.78 | **0.75** | 1.36x | 0.3 / 4.6 / 0.5 s |
| sigmoid-odd-size | 1.89 | 1.13 | 1.20 | 0.59 | - | **0.85** | 0.69x | 0.3 / 5.8 / 0.7 s |
| sigmoid-small-heads | 4.24 | 2.15 | 2.45 | 1.03 | 0.73 | **0.69** | 1.47x | 0.3 / 4.6 / 0.5 s |

**Vision transformers,** changed by `fuse_linear` and `trim_attention`. `torch.compile` already calls PyTorch's fast attention here. The loop's agent didn't get
`vit-huge-layer` and `image-windows`:

| Program | As it is | `torch.compile` | `max-autotune`, as shipped | its fastest kind | **With the pass** | Against the fastest kind | Compile: `torch.compile` / that kind / ours |
|---|---|---|---|---|---|---|---|
| image-windows | 0.69 | 0.52 | 0.56 | 0.39 | **0.30** | 1.31x | 1.5 / 11.6 / 1.4 s |
| vit-base | 12.06 | 11.06 | 12.13 | 10.63 | **10.20** | 1.06x | 3.9 / 23.0 / 7.5 s |
| vit-base-one-image | 2.89 | 2.41 | 3.39 | 2.33 | **1.92** | 1.17x | 3.6 / 21.9 / 8.9 s |
| vit-huge-layer | 0.90 | 0.87 | 1.11 | 0.85 | **0.83** | 1.02x | 1.1 / 23.0 / 1.7 s |
| vit-large-6-layers | 6.75 | 6.38 | 7.47 | 6.19 | **5.55** | 1.10x | 2.2 / 20.3 / 5.1 s |

The first three are whole models with random weights: ViT-Base with 8 images and with one, and 6 layers of ViT-Large with 4.
`vit-huge-layer` is the attention of one layer, and `image-windows` attention in windows of 7 by 7.

The other 10 programs are left alone. Their times stay within 2% of `torch.compile` ([three starts](../results/pytorch-pass.json)).
We didn't time `max-autotune` on them.

Medians of [five starts](../results/pytorch-autotune.json), with `python pytorch/measure.py --again --tuned --rivals` and the same with `--held-out`.
An app restart cut off `padded` in the fifth start, so that one ran again. We wrote all
of these programs ourselves, so this isn't a blind test.

## Related work

- **[FlexAttention](https://arxiv.org/abs/2412.05496)** is the kernel that this pass calls. You describe a mask in a small
  function, and it skips blocks.
- **PyTorch's own matcher.** `torch.compile` already finds attention in ordinary code and calls the built-in function for it
  ([31 patterns](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/_inductor/fx_passes/fuse_attention.py) in PyTorch 2.16). Our pass does the same for more kinds of
  masks, and skips what they hide.
- **[FlashSigmoid](https://arxiv.org/abs/2409.04431)** (ICLR 2025) from Apple is a hand-made kernel for sigmoid attention, built on
  FlashAttention-2. `fuse_sigmoid` has the same basic idea, one kernel that never stores the scores, and applies it to ordinary code. We
  didn't compare their speeds.
- **[Flashlight](https://arxiv.org/abs/2511.02043)** (MLSys 2026) is the closest that we found. It turns ordinary attention code, also with
  a mask, into one fused kernel of its own. Its paper says that it doesn't skip hidden blocks.
- **[Transformers](https://github.com/huggingface/transformers)** makes FlexAttention's block masks itself when you pick
  FlexAttention for one of its models.
- **[TorchTitan's graph trainer](https://github.com/pytorch/torchtitan/tree/main/torchtitan/experiments/graph_trainer/autoresearch)** from
  Meta also has an agent that edits passes for PyTorch programs, for training on large GPUs. A change there has to give
  the same numbers as plain PyTorch, bit for bit.
