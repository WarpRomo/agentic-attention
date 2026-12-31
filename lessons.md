# What we know so far

Agents get this file. Keep it short: replace what's out of date. Times are for the practice programs.

**What works, and where**
- *Neighbouring lanes take neighbouring numbers* (`neighbours`). One read serves them all. It helps on both chips, most on Intel, and also sets up NVIDIA's matrix units for linear attention.
- *Undo repeated heads* (`shared_heads`). It helps grouped-query a lot on both chips, and nothing else.
- *Matrix multiply for 16 lanes* (`intel_matmul`). It needs Intel's lane-sharing instructions, so it doesn't carry over.
- *Softmax attention in one kernel* (`one_kernel`, NVIDIA). Scores stay in registers instead of going through memory four times. It made all five softmax programs 1.6x to 2.6x faster. Rows are scaled down when a larger maximum turns up. It needs 16-bit numbers. Not tried on Intel.
- *Skip masked blocks* (`skip_masked`, Intel). The mask's own formula tells if a whole block is masked, and then its loop runs zero times. Causal went from 17.4 to 10.8 ms and sliding-window from 22.0 to 9.4. All lanes must skip together, and `v` is checked for infinity and NaN first, because 0 times those must stay NaN. Knowing that `Tensor.ones` holds only ones saves reading the mask: sliding-window now takes 7.4 ms.
- *Round uneven sizes up* (`even_sizes`). Matrix-multiply plans need sizes that divide by 16 or 8. This copies the inputs into slightly larger tables, hides the extra keys, and drops the extra answers. Causal with 1,000 tokens went from 26 to 1.2 ms on NVIDIA and from 88 to 13 on Intel. The mask has to be rebuilt from its formula at the larger size, or `skip_masked` no longer recognises it.

**Tricks that didn't make it**
- *Skip a loop when a mask throws its answer away.* It helped on Intel until lanes shared rows, then did nothing. On NVIDIA it never helped.
- *Fused multiply-add.* No change on NVIDIA. On Intel only about 1% is left now that `intel_matmul` widens numbers itself.
- *Read the mask a byte at a time, but fewer bytes.* About 1% on average on Intel, nothing on NVIDIA.

**What's still slow**
- NVIDIA: softmax attention takes about 0.75 ms in one kernel, and PyTorch about 0.4 to 0.6 ms. The matrix work seems to be the limit now, not memory: leaving out the reads of keys and values only saved 0.1 ms. Sharing loads through local memory and longer steps didn't help.
- NVIDIA: `one_kernel` skips blocks that a mask's formula hides, but not masks read from memory or added as 0 and -inf.
- Intel: 1,008 tokens take 28 ms and 1,024 take 11, because `skip_masked` walks over pairs of 16-token blocks.
- Both chips: `even_sizes` leaves linear attention alone at sizes that divide by 8, because the copies cost more than they save on Intel. It also doesn't touch the other matrix multiplies of a model, like the feed-forward layers. On NVIDIA with 1,000 tokens those now take most of the time.
- Intel: linear attention takes 4.9 ms, and PyTorch 2.8. Its step `k.T @ v` is 60% of the time, and no pass touches it.
- Intel: the softmax steps seem limited by memory speed (about 55 GB/s).
- One token of Gated DeltaNet barely improved on either chip. It is three small kernels.

**Good to know**
- More unrolling is not always faster. With 8 rows on Intel some kernels ran out of registers and took 5 times as long.
- Instructions that join lanes must run in every lane, so they need their own line of code, outside any `if`.
- `measure.steps` gives true times per kernel. `DEBUG=2` doesn't, inside a `TinyJit` here.
- `CUDA` in tinygrad writes PTX, not C. `render` only works for OpenCL.
- `.simplify()` an index before matching on its terms.
- A pass that only fires at some sizes can pass the small checks without ever running. Make sure yours applies.
- Sizes can be a formula (`UOp`) that is only known when the program runs, as in language models. Then `n % 16 == 0` is always False and `if n % 8` crashes. Check `all_int(shape)` first. A loop's `vmax + 1` is only its largest possible length, and `PADTO` needs a fixed one.
- The checks now include shared key heads with a growing length, 32-bit times 16-bit layers with infinities, NaNs and huge numbers, and a norm before a layer at full size. The lessons below were written before that.

**From an earlier run**
- Round 1, qwen3.5-0.8b: Full-precision matrix multiplies: lanes share rows and reuse every read (accepted). The loop measured: reads 2.28x (235 to 535 tokens/s), writes 1.76x (44 to 78 tokens/s).
  - *Share reads in full precision* (`share_reads`, NVIDIA). The layers of a language model multiply 32-bit numbers with 16-bit weights, so matrix units don't fit and plain loops took most of the time. Lanes now stand side by side along a row, and each reuses what it read for up to 4 rows and 8 tokens. Qwen3.5-0.8B reads 2.28x and writes 1.76x faster. The practice programs didn't change: they use 16 bits.
  - My guess at why, from reading the code and not measured separately: too few reads were under way at once, and weights were read again for every token. That is why it picks 8 or 32 lanes per row by the number of teams. The limits (256 teams, 4 rows, 8 tokens) are estimates that nobody has tuned.
  - An odd number of tokens (19 in the convolution step: 3 old and 16 new) is padded to 20 with `PADTO`, so lanes can still share. It is only done if it adds at most 10% work.
  - Not tried: rounding the 32-bit side to 16 bits for the matrix units. It could overflow and loses precision. Still open: the Gated DeltaNet steps (many sums in one kernel, so this pass skips them), chunks of 32 tokens that take over 120 s to compile, and Intel.
- Round 2, qwen3.5-0.8b: Recurrent attention in one kernel, with its memory kept in registers (accepted). The loop measured: reads 3.99x (563 to 2244 tokens/s), writes 1.00x (81 to 81 tokens/s).
  - *Recurrent attention in one kernel* (`recurrent`, NVIDIA). tinygrad worked out the memory table again from the start for every few tokens. Now 8 lanes share a row, keep it in registers through all tokens and join sums in local memory. Reading went from 1820 to 456 ms for 1,024 tokens (3.99x): about 1.8x at 16 tokens at once, the rest because chunks of 32, 64 and 128 now compile, in 12 to 19 s.
  - With one token at a time it made writing slower (0.97x), so it needs two tokens or more. My guess at why: nothing is worked out twice then, and the old table is first copied by a kernel of its own, because it depends on whether the text just started. Reading that table directly would save the copy, also when reading a prompt. Not tried.
  - Reads have to wait for the step before them (`.after(...)`). The reason is from reading the code, not measured: tinygrad puts loads as early as it can, so all tokens' keys would fill the registers.
  - Sums down columns, as in `gated-deltanet-token`, never matched in the first version. Why is not known, and that part was removed. Check "before" against the report: a game made the first run look like 7x.
- Round 3, qwen3.5-0.8b: Untangle heads from growing lengths, so full-precision attention scores share reads (accepted). The loop measured: reads 1.21x (2194 to 2655 tokens/s), writes 1.02x (76 to 77 tokens/s).
  - *Attention scores over a growing memory* (`growing_length` + `share_reads`, NVIDIA). When heads share keys and the length is a variable, tinygrad leaves `position // length` in every read, which hides the loops from all passes. Cancelling it lets `share_reads` plan the 32-bit `q @ k`. Qwen3.5-0.8B reads 1.21x faster (2194 to 2655 tokens per second); writing 1.02x may be noise. Practice programs don't change.
  - A variable number of rows is rounded up to 16: extra rows repeat the last one, and their stores are switched off. No time was measured per kernel, so how much each part helps is not known.
  - The first try crashed only in the real model (`failed to render MULACC`), after all checks passed. With more than 3 loops over teams tinygrad multiplies sizes, and code that launches kernels can't do `variable * 4 + 32`. Putting the variable loop first avoids it. The tiny model has one key head, so the checks don't cover shared keys with a growing length. That combination is only timed, its answers are not compared: run `models.py --weights` to check.
  - Still open: `weights @ v` over a growing length (about 5% of reading before this change). There the sum itself has the variable length, and `share_reads` leaves it alone.
- Round 4, qwen3.5-0.8b: Large full-precision multiplies reuse inputs for more rows and join fewer sums (too little gain). The loop measured: reads 0.97x (2733 to 2663 tokens/s), writes 1.00x (80 to 80 tokens/s).
  - Nothing accepted. Three changes to `share_reads` (NVIDIA) for large multiplies, judged on reading Qwen3.5-0.8B. No time per kernel was measured, so every reason below is a guess.
  - *A lane takes 8 rows instead of 4* (with 8 tokens): 1.016x, the only gain, measured once and so close to noise. It halves the reads of 32-bit inputs, so those reads are probably not the main limit.
  - *Teams of 128 lanes that share rows or tokens in a core's cache, plus tokens as the fastest loop over teams*: 0.97x. Both were handed in together, so it's unknown which one hurt.
  - *4 lanes per row instead of 8, to join fewer sums, on top of the 8 rows*: 0.97x, so it lost about 4% against 8 rows alone. Not tried: 16 tokens by 4 rows (reads weights half as often), and `recurrent` (16% of reading).
- Round 5, qwen3.5-0.8b: Full-precision multiplies: 16 tokens share each weight read, products add fused. (accepted). The loop measured: reads 1.04x (2675 to 2786 tokens/s), writes 1.01x (76 to 76 tokens/s).
  - *16 tokens share each weight read, and products are added with one fused instruction each* (`share_reads`, NVIDIA). Reading Qwen3.5-0.8B went from 383 to 367 ms for 1,024 tokens (1.04x). Writing is 1.01x, which could be noise. The practice programs didn't change speed.
  - Both changes were handed in together, once, and no kernel was timed alone. So it's unknown which one helped, and 1.04x is not far above the 1.03x limit.
  - I expected much more from halving the weight reads. Together with round 4 (halving the reads of the other input gave 1.016x), my guess is that memory reads are no longer the main limit of these multiplies. Converting 16-bit weights to 32 bits, addresses and too few teams at once (more registers per lane) are untested suspects.
  - Not tried: `recurrent` (13% of reading). It writes out all 128 tokens as one long line of code, which may not fit the chip's instruction cache. A real loop over tokens would test that guess.
- Round 6, qwen3.5-0.8b: Split 32-bit numbers into two 16-bit halves for NVIDIA's matrix units. (accepted). The loop measured: reads 1.19x (2818 to 3362 tokens/s), writes 1.00x (77 to 77 tokens/s).
  - *32-bit times 16-bit on the matrix units* (`two_halves`, NVIDIA). Each 32-bit number is split into two 16-bit ones, scaled by its token's largest number, so nothing is simply rounded to 16 bits. Reading Qwen3.5-0.8B went from 363 to 305 ms for 1,024 tokens (1.19x), in chunks of 128. Writing and the practice programs are unchanged: they have no such multiply with 16 or more tokens.
  - Small chunks got slower (one run each, against earlier runs): 16 tokens took 937 -> 1306 ms and 32 took 599 -> 722. 64 was about equal. My guess: both halves cost the same work for few tokens, and there are fewer teams. `share_reads` should probably keep those: try a minimum of 64 tokens. The limits (4 tiles of tokens, 4 of rows, 128 teams) are untuned guesses.
  - Answers that aren't finite are worked out again in a 32-bit loop that normally runs zero times. The checks probably never run that loop: their infinities and NaNs are in programs this pass doesn't touch. A check with an infinity in a 32-bit input times a 16-bit matrix would test it.
  - The first try crashed on a number times itself: both factors are the same object, so filtering one out removed both. No kernel was timed alone, so what limits it now is unknown.
- Round 7, qwen3.5-0.8b: Writing one token: fold norm sums and gates into the multiplies. (accepted). The loop measured: reads 1.00x (3573 to 3573 tokens/s), writes 1.11x (81 to 89 tokens/s).
  - *Fewer steps per written token* (`one_token`, NVIDIA). Writing Qwen3.5-0.8B went from 396 to 358 ms for 32 tokens (1.11x). Reading and the practice programs kept the same time. Each layer now finds the norm of its input along the way, because sum(w * x / size) = sum(w * x) / size, and gate, sigmoid and up are one kernel. `share_reads` gives sums of equal length one loop.
  - Why, partly a guess: a token took about 460 kernels, and most do almost nothing. By my count from the report about 96 are gone, so each cost about 12 us. The kernels were not listed again afterwards, so that count and the split between the two tricks are not measured. The report takes the cheapest launch off every kernel, which hides this cost.
  - tinygrad gives a sum its own kernel when its answer is spread over a larger shape, or used behind two different reshapes. Working the sum out in the full output shape, with a different number of empty dimensions for each user, keeps it inside. The checks only run the several-sums plan at small sizes (8 lanes per row); the 32-lane one ran only in the timed model, where answers aren't compared.
  - Still open for writing: the norms of q and k per head (sums of 128 numbers), and one-token Gated DeltaNet, which still takes many small kernels per layer. `recurrent` skips single tokens because of the extra copy of the old table; reading that table directly might fix it.

**From the last automatic run**
- Round 1, normal: Skip score blocks that a mask hides, inside the one-kernel softmax. (accepted). The loop measured: 1.21x on NVIDIA.
  - *Skip masked blocks inside `one_kernel`* (NVIDIA). Causal went from 0.92 to 0.66 ms (1.40x), sliding-window from 0.91 to 0.35 (2.58x), and causal with 1,000 tokens from 1.15 to 0.91 (1.28x). The other programs were 1.00x. `skipping` asks `possible` (moved here from `skip_masked`) whether the mask's formula needs any score of a team's 64 queries by 64 keys. If not, an inner loop runs zero times instead of twice. All lanes decide alike, because the loop has barriers.
  - *0 times infinity must stay NaN.* A small extra kernel notes, per block of 64 keys, whether `v` holds an infinity or NaN, and those blocks still run. So the multiply with `v` is skipped too, not only `q @ k`. The table has one number per head and block, because I expected a single yes or no for all of `v` to be slow to reduce. That is a guess: neither that nor the extra kernel's own time was measured.
  - *How to write it:* make the loop's length `needed.where(2, 0)` and use `pair * 2 + inner` as the step, so every read of keys and values depends on the inner loop and isn't done early. Give `KernelInfo` an empty `Estimates()`, because tinygrad can't count such a loop. It only skips from 256 keys up, in multiples of 64. That limit is untuned.
  - *Not tried:* masks that are added (0 or -inf) or read from memory still compute everything. With an added mask, a NaN score stays NaN, so skipping needs a check of `q` and `k` too. Causal still computes 9/16 of its blocks at 1,024 tokens; smaller teams would skip more, but share fewer reads. `normal` is unchanged at about 0.8 ms. The move of `possible` out of `skip_masked` was not run on Intel.
