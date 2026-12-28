# What we know so far

Agents get this file. Times are for the practice programs.

**Tricks that didn't make it**
- *Skip a loop when a mask throws its answer away.* On Intel it gave 1.49x on causal and 1.35x on sliding window by itself, but nothing once lanes shared rows. On NVIDIA it gave nothing.
- *Fused multiply-add on NVIDIA.* No change. It does help on Intel.
- *Different unrolling for NVIDIA's matrix units.* An agent tried 13 layouts, and none beat tinygrad's own on `normal`.

**What's still slow**
- Intel: `q @ k.T`, above all with a mask (about 14 ms for causal, 37 ms for sliding window). Our row-sharing pass makes all 16 lanes repeat the work after the join, and only one writes. An unchecked experiment put the lanes along the output tokens instead, with 8 rows and 8 steps unrolled and no join. It took 9 to 10 ms on all three. The sliding-window mask is read one byte at a time, which may cost over 20 ms.
- NVIDIA: the two matrix multiplies. Both go through the full table of scores in memory.

**Good to know**
- More unrolling is not always faster. With 8 rows on Intel some kernels ran out of registers and took 5 times as long.
- Instructions that join lanes must run in every lane, so they need their own line of code, outside any `if`.
- Times per kernel from `DEBUG=2` are wrong inside a `TinyJit` here. Totals are right.
- `CUDA` in tinygrad writes PTX, not C. `render` only works for OpenCL.
- A pass that only fires at some sizes passes the small checks without ever running. Count how often yours applies.
