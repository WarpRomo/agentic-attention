# What we know so far

Agents get this file. Keep it short: replace what's out of date. Times are for the practice programs.

**What works, and where**
- *Lanes share a row* (`neighbours`). Neighbouring lanes read neighbouring numbers, so one read serves them all. It helps on both chips, most on Intel.
- *Undo repeated heads* (`shared_heads`). It helps grouped-query a lot on both chips, and nothing else.
- *Matrix multiply for 16 lanes* (`intel_matmul`). It needs Intel's lane-sharing instructions, so it doesn't carry over.
- *More neighbours per matrix-unit lane* (`nvidia_matmul`). Intel's chip here has no matrix units.

**Tricks that didn't make it**
- *Skip a loop when a mask throws its answer away.* It helped on Intel until lanes shared rows, then did nothing. On NVIDIA it never helped.
- *Fused multiply-add.* No change on NVIDIA. On Intel only about 1% is left now that `intel_matmul` widens numbers itself.
- *Read the mask a byte at a time, but fewer bytes.* About 1% on average on Intel, nothing on NVIDIA.

**What's still slow**
- NVIDIA: softmax attention is behind PyTorch, which does it all in one kernel. Ours writes the full table of scores to memory and reads it back several times. A pass can define `graph` to change the program before it's split into kernels.
- NVIDIA: the last multiply works out each `exp` 4 times.
- Intel: the softmax steps seem limited by memory speed (about 55 GB/s).
- One token of Gated DeltaNet barely improved on either chip. It is three small kernels.

**Good to know**
- More unrolling is not always faster. With 8 rows on Intel some kernels ran out of registers and took 5 times as long.
- Instructions that join lanes must run in every lane, so they need their own line of code, outside any `if`.
- `measure.steps` gives true times per kernel. `DEBUG=2` doesn't, inside a `TinyJit` here.
- `CUDA` in tinygrad writes PTX, not C. `render` only works for OpenCL.
- `.simplify()` an index before matching on its terms.
- A pass that only fires at some sizes can pass the small checks without ever running. Make sure yours applies.
