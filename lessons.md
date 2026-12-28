# What we know so far

Agents get this file. Keep it short: replace what's out of date. Times are for the practice programs.

**What works, and where**
- *Neighbouring lanes take neighbouring numbers* (`neighbours`). One read serves them all. It helps on both chips, most on Intel, and also sets up NVIDIA's matrix units for linear attention.
- *Undo repeated heads* (`shared_heads`). It helps grouped-query a lot on both chips, and nothing else.
- *Matrix multiply for 16 lanes* (`intel_matmul`). It needs Intel's lane-sharing instructions, so it doesn't carry over.
- *Softmax attention in one kernel* (`one_kernel`, NVIDIA). Scores stay in registers instead of going through memory four times. It made all five softmax programs 1.6x to 2.6x faster. Rows are scaled down when a larger maximum turns up. It needs 16-bit numbers and sizes that divide by 16. Not tried on Intel yet.
- *Skip masked blocks* (`skip_masked`, Intel). The mask's own formula tells if a whole block is masked, and then its loop runs zero times. Causal went from 17.4 to 10.8 ms and sliding-window from 22.0 to 9.4. All lanes must skip together, and `v` is checked for infinity and NaN first, because 0 times those must stay NaN. Knowing that `Tensor.ones` holds only ones saves reading the mask: sliding-window now takes 7.4 ms.

**Tricks that didn't make it**
- *Skip a loop when a mask throws its answer away.* It helped on Intel until lanes shared rows, then did nothing. On NVIDIA it never helped.
- *Fused multiply-add.* No change on NVIDIA. On Intel only about 1% is left now that `intel_matmul` widens numbers itself.
- *Read the mask a byte at a time, but fewer bytes.* About 1% on average on Intel, nothing on NVIDIA.

**What's still slow**
- NVIDIA: softmax attention takes about 0.75 ms in one kernel, and PyTorch about 0.4 to 0.6 ms. The matrix work seems to be the limit now, not memory: leaving out the reads of keys and values only saved 0.1 ms. Sharing loads through local memory and longer steps didn't help.
- NVIDIA: masked blocks are still computed inside `one_kernel`. Skipping `q @ k` there could save about half of causal and most of sliding-window. Keep the multiply with `v`.
- Both chips: sizes that don't divide by 16 are far slower, because tinygrad's plans for matrix multiplies (and ours) need sizes that divide by 16 or 8. Otherwise they fall back to plain loops. Causal in ms, plain / ours / PyTorch: NVIDIA with 1,000 tokens 25.7 / 25.7 / 0.43, and Intel 181 / 182 / 10.8. With 1,008 tokens both are fine. With 1,001 on Intel ours is slower than plain (296 against 275).
- `one_kernel` declines 32-bit inputs and uneven sizes. `neighbours` and `shared_heads` still help there.
- Intel: linear attention takes 5.0 ms, and PyTorch 2.8.
- Intel: the softmax steps seem limited by memory speed (about 55 GB/s).
- One token of Gated DeltaNet barely improved on either chip. It is three small kernels.

**Good to know**
- More unrolling is not always faster. With 8 rows on Intel some kernels ran out of registers and took 5 times as long.
- Instructions that join lanes must run in every lane, so they need their own line of code, outside any `if`.
- `measure.steps` gives true times per kernel. `DEBUG=2` doesn't, inside a `TinyJit` here.
- `CUDA` in tinygrad writes PTX, not C. `render` only works for OpenCL.
- `.simplify()` an index before matching on its terms.
- A pass that only fires at some sizes can pass the small checks without ever running. Make sure yours applies.
