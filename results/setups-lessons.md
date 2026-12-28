# What we know so far

From writing the first two passes by hand and timing them on Intel.

- Lining lanes up with memory, so one block read serves all 16, made `softmax @ v` about 15 to 20% faster, and linear attention 1.3x. It only fires when an output axis is the one that walks through memory in order, so it helps one step out of four or five.
- Widening 16-bit numbers before multiplying gave another 5 to 10% on matrix multiplies, more together with block reads.
- Two steps stand out as slow, and we don't know why yet. Working out scores with a mask takes about 52 ms, against 14 ms without one. And the softmax's sum over a large table of scores (128 MB) takes about 83 ms, while the same step on 64 MB takes about 2.5 ms.
- BEAM search was still running after several minutes on one program, so we stopped it.
- tinygrad's `DEBUG=2` times per kernel are wrong inside a `TinyJit`. Use `measure.steps`.
