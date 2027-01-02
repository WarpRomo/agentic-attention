# Models that other people wrote

Back to the [README](../README.md).

We wrote all the PyTorch and JAX programs in our tables ourselves. So they can't say how much our passes do for models that people really use.
This test can. The plan below was written and committed before the first timing of a picked model.

## The plan (January 1, 2027)

**Questions:** how many widely used models do our passes change at all? And are those faster than with the best that PyTorch and JAX do
without us?

**What we expect:**

- On PyTorch, all four passes are on in this test, also the [optional](PYTORCH.md#optional-fuse_linear) `fuse_linear`.
- On PyTorch, `fuse_linear` and `trim_attention` change most of the vision transformers and some of the text models. They gain a few percent, and
  some models get slower.
- Language models gain nothing. Transformers already calls PyTorch's fast attention, which is what `skip_hidden` does for ordinary code.
- No picked model uses sigmoid attention.
- On JAX, few models change or none. Keras calls cuDNN by itself, and it gets its masks as an input, which our passes leave alone.

**Which models.** [pick.py](../pick.py) picks them, and nobody can choose by hand:

- The 200 most downloaded models on Hugging Face for each of four tasks: writing text, filling in words, classifying pictures, and turning pictures
  into features. From the top, the first five of each that pass these rules.
- Left out: models that need permission and copies of those, other libraries than Transformers and timm, models that bring their own code,
  versions with smaller numbers, no safetensors file, and more than 4 GB of weights.
- One model for each architecture, so that it isn't Qwen five times.
- [The list](../results/models-picked.json), with the reason for each model left out. Some have no attention at all, such as ResNet.

**JAX:** the same models and weights with the code of Keras Hub, where it can load them. The others are listed as such.

**Inputs:** text with 1 x 512 and 8 x 128 random tokens, without padding. 1 and 8 pictures of random numbers, in the size that the model wants.
Real weights, in 16 bits on the GPU and 32 on the CPU. Language models read a prompt and score the next token. They don't write.

**First look, no timing:** which passes change the model, and how far the answers are from the same model in 32 bits, with and without the
passes. If no pass changes it, the compiled program is the same, so it isn't timed and counts as "no change".

**Timing:** every model that changes, in five fresh starts, in a random order. In each start the versions take turns, 25 rounds:

- PyTorch: as it is, `torch.compile`, `torch.compile` with `max-autotune`, and our passes with each of those two. `max-autotune` tries many kernels, so it
  takes longer to compile.
- JAX: `jax.jit`, `jax.jit` with Keras's fast attention, and with our passes.

**The measure:** the time of the fastest version without our passes, divided by the time with them, in the same start. Our default against all of theirs comes
first, because that's what somebody gets who changes one line. Our `max-autotune` version stands next to it.

- **Faster** only if all five starts are above 1x, **slower** if all are below. Otherwise **about the same**.
- We give the median, the lowest and the highest. No average over all models.

**When it ends:** after five starts. A start is only repeated if another program used the chip, and then we say so. Every picked model is reported, also if it
fails.

**Our own programs, in the same way.** The tables in [PYTORCH.md](PYTORCH.md) and [JAX.md](JAX.md) rested on three starts, and PyTorch's best there
left out `max-autotune`. We time them again in five starts, with `max-autotune` in PyTorch, and those numbers replace the old ones, whatever they are. PyTorch's are in.

**Added later on January 1, also before any timing of these or of a picked model:**

- **All of `max-autotune`.** On a GPU with fewer than 68 cores, PyTorch leaves its own matmul kernels out of `max-autotune`, because they take long to
  compile. Ours is such a GPU. So PyTorch's and ours are also timed with `max_autotune_gemm_min_sms=1`, which brings them back. It counts as one of PyTorch's ways.
- **Without CUDA graphs.** `max-autotune` turns them on, and they copy the inputs in every run. So both kinds above are also timed with `triton.cudagraphs=False`.
  A kind that's the fastest `max-autotune` on none of our programs in the first start is left out of the other four. The one that PyTorch ships always stays.
- **KernelBench.** Other papers use [KernelBench](https://github.com/ScalingIntelligence/KernelBench), a set of PyTorch programs for agents that write kernels.
  [kernelbench.py](../pytorch/kernelbench.py) takes each of its problems whose code has the word "softmax" or "attention", at commit 423217d. That also finds programs with
  a softmax but no attention, and they stay in. Sizes and inputs are KernelBench's own. It uses 32 bits, where most of our passes do nothing, so we run each problem in
  32 and in 16 bits. The exact answer is from a run in 64 bits.
- **Compile time:** we note how long the first call takes, next to the times.
- **We also count** how many models get faster by at least 5%, slower by at least 5%, or neither.
- **No pass is changed** during the test. If one gives a wrong answer, we report it, leave that model out of the count, and repair it afterwards.

**Corrected on January 1 after a review, also before any timing of these or of a picked model:**

- **Answers:** a model counts as wrong by the same rule as in our checks, `wrong` in [judging.py](../judging.py).
- **Every start** begins with empty compile caches, and the order of compiling is random.
- **Models that PyTorch cuts into several graphs:** the first script only looked at the last graph, so it could miss a change.
- **Keras:** its fast attention is timed on, off and as Keras chooses by itself.
- **`vit-base-patch16-224` isn't new to our passes.** One of our own practice programs has the same shapes. So its result is reported, but not
  as evidence that the passes carry over.
- **Five starts on one side** happen by chance for 1 setting in 16, if nothing really differs. So single small gains or losses mean little.
- **Stronger versions by hand** for our own `cosine`, `packed` and `padded`, in PyTorch and JAX.

**What we knew when writing this.** We tried the scripts on four models that aren't on the list: a tiny Qwen3, DistilRoBERTa, ViT-Tiny and
DINOv2 small, with one start each on PyTorch. With our passes, DistilRoBERTa was slower than with `torch.compile`, DINOv2 small a little faster, and ViT-Tiny slower than with
`max-autotune`. That's why `max-autotune` is in the plan. We changed the rule for picking three times after seeing its list, and never after a timing of a model on it: it
left out models for having an extra ONNX file, it believed wrong sizes, and it let in a copy of a model that needs permission. We also added the fourth task,
because three of the five models for classifying pictures have no attention.

The trials with PyTorch, in ms and with one start each, so only as a record of what we knew:

| Model | Input | `torch.compile` | `max-autotune` | With our passes |
|---|---|---|---|---|
| ViT-Tiny | 1 picture | 1.36 | 0.67 | 1.15 |
| ViT-Tiny | 8 pictures | 2.28 | 1.68 | 1.85 |
| DistilRoBERTa | 8 x 128 tokens | 6.65 | 6.48 | 8.89 |
| DistilRoBERTa | 1 x 512 tokens | 4.06 | 3.95 | 4.42 |
| DINOv2 small | 1 picture | 4.81 | 4.58 | 4.31 |
| DINOv2 small | 8 pictures | 29.60 | 28.99 | 27.70 |

**For our own sigmoid programs** we also time [triton-sigmoid](https://pypi.org/project/triton-sigmoid/) 0.1.2, a package with a kernel made by hand
([rivals.py](../pytorch/rivals.py)).
**KernelBench** in 16 and in 32 bits is reported apart, never as one number.
