# JAX and XLA

Back to the [README](../README.md).

The same kind of passes for XLA, the compiler behind JAX, and the same agent loop. They work on the CPU and on an NVIDIA GPU. There are two:

- **`only_visible`** skips what a fixed mask hides, by cutting the work into pieces. It was written directly with Claude Code, not in the loop.
- **`cudnn_attention`** hands whole attentions to cuDNN, NVIDIA's library. An agent in the loop wrote it
  ([the round](LOOP.md#a-round-in-jax)).

## Use it on your own model

With this repo's folder on the Python path:

```python
from xla.compiler import jit

model = jit(model)      # instead of jax.jit(model)
```

`jit` takes only the function. What doesn't work is under [known faults](#known-faults).

To see which passes changed the last program, print `xla.compiler.fired`. An empty list means that you got plain `jax.jit`.

**You need** Linux or WSL and JAX. Tested with JAX 0.12.2 on an Intel Core Ultra 7 255HX and an RTX 5060 laptop GPU. Nobody has tried it on a
TPU. Another version of JAX may not work, because the way in uses private parts of it.

## What the passes do

### `cudnn_attention`, on NVIDIA

`jax.jit` runs attention as three kernels, and in between it writes every score to memory. cuDNN has one kernel for all of it, which keeps
the scores on the chip and skips what a causal mask or a sliding window hides. In JAX you get it by calling
`jax.nn.dot_product_attention` with `implementation="cudnn"`. The pass does that for ordinary code.

cuDNN can treat infinities, NaNs and huge scores differently. So the program looks at the largest numbers first, and runs the old steps if
they are too large.

**The idea isn't new.** From 2023 until [February 2025](https://github.com/openxla/xla/commit/cae096dd1b), XLA had a pass of its own that found attention and
called cuDNN. It was off unless a user switched it on. Now JAX users call it themselves. Different here are the sliding windows and the look at the largest numbers.

**What it leaves alone:** 32-bit numbers, fewer than 128 x 128 scores per head, and heads whose size isn't a multiple of 8 or is over 256.

### `only_visible`

If a mask only depends on sizes, the pass works it out while compiling. It cuts the queries into 8 pieces, and each piece only gets the keys
from the first to the last that it can see. That works on any chip that XLA has code for, but a kernel that skips hidden parts itself is
faster.

**What it leaves alone:** masks that come in as an input, depend on the data or differ per head, masks that hide too little, JAX's own
attention function, and attention written in a way it doesn't recognise.

## How well XLA fits

**It fits well.** `jax.export` gives a program as text before XLA sees it, and runs a changed one. The text is a plain list of steps, so a pass
can read and change it without any part of XLA's own code.

- **What was new to build:** about 1,200 lines of Python in [xla/](../xla), without the passes. 266 of them plug the passes in, and the rest are programs, checks,
  timing and an example. The loop and the judge of the answers are shared with tinygrad and PyTorch. It took Claude Code less than a day.
- **Two kinds of chips, one way in.** The same passes and checks run on the CPU and the GPU.
- **Where it fits less:** our passes can't bring a kernel of their own, as they can in tinygrad and PyTorch. They rearrange XLA's steps or call
  libraries that JAX knows. JAX has a way to add kernels (`jax.ffi`), which we didn't try. XLA's source is public but not part of the installed
  package, and we didn't give it to the agent. So it couldn't read how XLA picks kernels.
- **More steps take longer to compile.** On NVIDIA, causal attention cut into pieces took 10 seconds, because XLA tries several ways for each matrix
  multiply. With `cudnn_attention` it takes 0.4, and on the CPU 0.1.

## Checks

Each answer is compared with the same program without the passes, and with one in 64 bits. The 775 checks on each chip
cover masks written in different ways, odd sizes, infinities and NaNs, and 250 random programs. All are right. On NVIDIA,
`cudnn_attention` changes 282 of them and `only_visible` 81. On the CPU, `only_visible` changes 196.

```
DEV=CUDA python xla/checks.py --random 250 --seed 2000
```

### Known faults

- **It doesn't take all settings of `jax.jit`,** such as `static_argnums`. Under `vmap` and `jvp`, with `jax.debug.print` or `pure_callback`, and for inputs on the CPU while
  JAX uses the GPU, the passes do nothing. For `vmap` there's a warning, and `jit(vmap(f))` works. `grad` works.
  Inside another `jax.jit` or `lax.scan`, `vmap` and `jvp` stop with an error instead: use `jit(vmap(f))` there too.
- **Large weights that aren't inputs make compiling slow.** Give them to the function as inputs.

Two reviewing agents read the code on January 1, 2027, and found more faults, in programs that the checks didn't have. `cudnn_attention` stopped the whole
Python process if the mask was an input. `only_visible` gave an error for a batch of 1 that mixes `einsum` and `@` and for scores in another type than the
inputs, and it gave infinity instead of NaN if `v` was infinite at a key that a query sees and at one that it doesn't. And the type of an answer could
depend on earlier calls with a plain Python number, or before a setting of JAX changed. New random programs found
one more: if a program writes the softmax by hand and its scores are too large, plain JAX gives NaN, and `cudnn_attention` gave a number
(from its first version, 397a992, to 87982c5). All of these are repaired, and there is a check for each. `cudnn_attention` now leaves a softmax alone if it doesn't take the largest score off first.

## Speed

"JAX at its best" is the fastest of `jax.jit` and JAX's own attention function called by hand, with cuDNN on NVIDIA. Medians of
[three starts](../results/jax.json), in ms, with `python xla/measure.py`. The loop's agent didn't get the
programs marked with *. We knew them when we wrote `only_visible` directly, so for that pass they aren't new.

**NVIDIA RTX 5060:**

| Program | `jax.jit` | JAX at its best | With our passes | Over JAX at its best |
|---|---|---|---|---|
| normal | 0.98 | 0.75 | **0.69** | 1.09x |
| causal | 0.97 | 0.54 | **0.47** | 1.13x |
| causal-1000-tokens | 0.98 | 0.54 | **0.48** | 1.13x |
| sliding-window | 1.84 | **0.16** | 0.23 | 0.70x |
| sliding-window-given | 2.53 | **0.16** | 0.23 | 0.70x |
| grouped-query | 1.00 | 0.74 | 0.73 | 1.00x |
| cosine * † | 1.05 | 1.05 | **0.74** | 1.39x |
| packed * | 1.87 | 0.70 | 0.73 | 0.96x |
| padded * | 0.64 | 0.56 | 0.54 | 1.04x |
| normal-long * | 1.90 | **0.71** | 0.77 | 0.92x |
| causal-short * | 0.50 | 0.40 | **0.33** | 1.20x |

**CPU:**

| Program | `jax.jit` | JAX at its best | With our passes | Over JAX at its best |
|---|---|---|---|---|
| causal | 40.0 | 40.0 | **29.3** | 1.37x |
| causal-1000-tokens | 38.0 | 38.0 | **28.1** | 1.36x |
| sliding-window | 64.6 | 64.6 | **15.8** | 4.11x |
| causal-short * | 22.6 | 22.6 | 21.9 | 1.04x |

† We didn't time `cosine` by hand, so that is over `jax.jit`. A person can scale the inputs and call cuDNN, which may be as fast as our passes.
For `packed` and `padded` there are also faster ways by hand than the ones in this table. [The next timing](MODELS.md) has all three.

- **Why causal attention beats cuDNN by hand:** these programs keep heads before tokens, and JAX's function wants it the other way around. So by
  hand, the data is turned before and after. The pass tells cuDNN to read it as it is.
- **Why a sliding window is slower than by hand:** cuDNN itself needs so little time there that looking at the largest numbers first counts. That's our
  explanation from the agent's estimate, and we didn't time that part alone.
- **On the CPU,** nothing changes clearly at 512 tokens. Times there move by up to about 10% from start to start, also for programs that no pass touches,
  so small differences mean nothing. `sliding-window-given` uses JAX's own attention function, which `only_visible` doesn't recognise: it takes 97 ms,
  and the same attention written out takes 16.

The other 7 programs on NVIDIA and 14 on the CPU are left alone.

**A small model with a sliding window.** Six layers, 4,096 tokens, each seeing the last 256. The weights are random. `DEV=CUDA python xla/example.py`:

| | NVIDIA | CPU |
|---|---|---|
| `jax.jit` | 45.8 ms | 1,016 ms |
| **With the passes** | **14.5 ms** | **462 ms** |

We wrote all of these programs ourselves, so this isn't a blind test.

