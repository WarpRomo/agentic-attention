# Every idea so far

Written by `python ideas.py`, so don't edit it.

The tables are what the loop measured. Below each one is what the agents wrote,
sorted by its wording. Nobody has checked their guesses.

## The first four rounds

Each round was started by hand. Each round had a short note from the session that ran it, saying which weak spot to look at. Round 1 was told that small attention kernels avoid a table of scores in memory, and round 3 was told to trim.

| Round | Working on | Idea | Result | Measured |
|---|---|---|---|---|
| 1 | causal, NVIDIA | Do softmax attention in one kernel, keeping scores in registers. | sent back: Not enough gain: 1.008x on average, and it needs 1.03x. | 1.01x on NVIDIA |
| 1 | causal, NVIDIA | Do softmax attention in one kernel, keeping scores in registers. | kept | 1.63x on NVIDIA |
| 2 | causal, Intel | Skip whole blocks of scores and weights that the mask throws away. | kept | 1.21x on Intel |
| 3 | linear, NVIDIA | Merge overlapping passes, share helpers, and read known masks from their formula. | kept | 1.04x on Intel, 1.05x on NVIDIA |
| 4 | causal-1000-tokens, NVIDIA | Pad uneven matrix multiplies to whole tiles, mask the extra keys | kept | 1.27x on Intel, 1.54x on NVIDIA |

**Round 1**

- *The agent reports:* *Softmax attention in one kernel* (`one_kernel`, NVIDIA): 1.6x to 2.6x on all five softmax programs. Scores stay in registers. Rows are rescaled when a larger maximum turns up. It needs half precision and sizes that divide by 16; otherwise it leaves the program alone. The `graph` hook in `compiler.py` never ran once anything had been scheduled before `use()`: tinygrad's compiled matcher keeps the first `get_kernel_graph` it sees. The pass swaps in `pm_schedule` with `compiled=False` when it's loaded. That line belongs in `compiler.py`. What limits it now looks like the matrix work, not memory: without key and value loads it only went from 0.74 to 0.64 ms. Sharing loads through local memory, staggering keys and reordering groups didn't help; 64 or more keys per step was slower. Beware: if you fix an address to test memory, the compiler moves the multiply out of the loop too.
- *Not tried, or still open:* Not tried: skip q @ k for blocks that are fully masked (about half of causal, most of sliding-window). Keep the multiply with v, or an infinity or NaN in a masked value no longer gives NaN as it does in plain tinygrad.

**Round 2**

- *The agent reports:* *Skip masked blocks* (`skip_masked`, Intel). The mask's formula tells if a whole block is masked, and then its loop runs zero times. Causal went from about 16 to 9 ms, sliding-window gained more. All lanes must skip together. `0 * v` must stay NaN for a bad v. One look through v (0.26 ms) decides that, far cheaper than multiplying. Do it row by row: one big reduce took 12 ms. The mask has to be noted at the reduce, in `graph`. A note on the weights adds buffers, and tinygrad then writes the weights to memory (3.7 ms).
- *Not tried, or still open:* Still slow in sliding-window: `q @ k` takes 4.6 ms, probably mostly writing -inf and reading the mask. Very large inputs that overflow 16 bits can give NaN in other rows than plain tinygrad. That was so before this pass too.

**Round 3**

- *The agent reports:* Trimming worked by merging: `nvidia_matmul` is now one function in `neighbours`, Intel's two matmul/read passes share their helpers, and `one_kernel` lets tinygrad handle vectors of 4 instead of listing numbers one by one. Knowing that `Tensor.ones` holds only ones took sliding-window on Intel from about 8.7 to 6.8 ms: the mask is no longer read from memory. The table itself is still filled. Leave tables that were partly overwritten alone. Checking maximums and sums for NaN once, up front, replaced fiddly per-row code in `skip_masked`. It costs about 0.25 ms. tinygrad splits a kernel that reads more than 3 buffers in the middle, so notes about masks must sit outside the softmax. In `one_kernel`, 32 keys per step still earns its line (16 is 10% slower). Bigger teams of lanes and reads of 8 instead of 4 columns bring 2% or less.

**Round 4**

- *The agent reports:* *Round uneven sizes up* (`even_sizes`, both chips). Copy inputs into tables padded with zeros, give extra keys a score of -inf, drop the extra answers. Causal with 1,000 / 1,001 tokens: NVIDIA 1.2 / 1.3 ms, Intel 13.3 / 13.3 ms. 32-bit inputs gain too. Rebuild a mask from its formula at the larger size. Simply padding it hid the causal part from `skip_masked`. Round long sizes to 32, not 16: `skip_masked` walks over pairs of blocks. That is also why 1,008 tokens still take 28 ms on Intel, against 11 for 1,024. Linear attention at sizes that divide by 8 is left alone: on Intel the copies cost more than they save. A loop over an odd count (filling a 1,001 x 1,001 mask) ran 1 lane per team; `PADTO` made it over 10 times faster. Known difference: with huge 16-bit inputs, plain loops overflow in single products and give NaN. Tiles add up in 32 bits, so a few of those NaNs become numbers.
- *Only its guess:* `one_kernel` also loses a few NaNs at even sizes when inputs hold infinities (probably tiny weights that plain rounds to 0).

## Repairing broken checks

The loop picked the work, wrote the prompts and judged every hand-in. The agents were the user's own coding agent. Steps by a person: 1.

| Round | Working on | Idea | Result | Measured |
|---|---|---|---|---|
| 1 | broken checks | Leave sizes alone that are only known when the program runs. | kept | 1.00x on Intel, 1.00x on NVIDIA |

**Round 1**

- *The agent reports:* Language models use sizes that are only known when the program runs. tinygrad then puts a formula (`UOp`) in the shape, so `n % 16 == 0` is always False and `if n % 8` crashes. `even_sizes` now leaves such multiplies alone: check `all_int(shape)` first. A loop's `vmax + 1` is only the largest length such a loop can have. `PADTO` only works on loops with a fixed length, so `even_sizes.plan` checks that too.
- *Only its guess:* `one_kernel` used it as the real length, so from reading the code it would have worked on too many keys or queries once the crash was gone. It now leaves these programs alone (`moving`).
- *Not tried, or still open:* Not done: these programs now get tinygrad's plain softmax on NVIDIA. `one_kernel` also skips fixed sizes whose mask or position uses a run-time variable. Passing the variable to the kernel as an argument (`lift_args`) might allow it, but that is untested.

## qwen3.5-0.8b

The loop picked the work, wrote the prompts and judged every hand-in. The agents were the user's own coding agent. Steps by a person: 7.

| Round | Working on | Idea | Result | Measured |
|---|---|---|---|---|
| 1 | qwen3.5-0.8b | Full-precision matrix multiplies: lanes share rows and reuse every read | kept | reads 2.28x (235 to 535 tokens/s), writes 1.76x (44 to 78 tokens/s) |
| 2 | qwen3.5-0.8b | Recurrent attention in one kernel, with its memory kept in registers | sent back: Something got slower: write on CUDA: 0.97x. | reads 4.09x (541 to 2216 tokens/s), writes 0.97x (78 to 76 tokens/s) |
| 2 | qwen3.5-0.8b | Recurrent attention in one kernel, with its memory kept in registers | kept | reads 3.99x (563 to 2244 tokens/s), writes 1.00x (81 to 81 tokens/s) |
| 3 | qwen3.5-0.8b | Untangle heads from growing lengths, so full-precision attention scores share reads | sent back: qwen3.5-0.8b failed on CUDA: No chunk size worked for after: {16: 'crashed: <python>/lib/python3.12/site-packages/tinygrad/renderer/llvmir.py", line 219, in _render_kernel     raise RuntimeError(f"failed to render {u.op} with {u.dtype} srcs {[x.dtype for x in u.src]}") RuntimeError: failed to render Ops.MULACC with dtypes.i32 srcs [dtypes.i32, dtypes.i32, dtypes.i32]'} | not timed |
| 3 | qwen3.5-0.8b | Untangle heads from growing lengths, so full-precision attention scores share reads | kept | reads 1.21x (2194 to 2655 tokens/s), writes 1.02x (76 to 77 tokens/s) |
| 4 | qwen3.5-0.8b | Multiplies share matrix rows between tokens through the caches | sent back: Not enough gain: 1.000x at best, and it needs 1.03x on average for the practice programs, or for the model's reading or writing. | reads 0.97x (2710 to 2641 tokens/s), writes 1.00x (77 to 77 tokens/s) |
| 4 | qwen3.5-0.8b | Large full-precision multiplies use every input for 8 rows, not 4 | sent back: Not enough gain: 1.016x at best, and it needs 1.03x on average for the practice programs, or for the model's reading or writing. | reads 1.02x (2732 to 2775 tokens/s), writes 1.00x (80 to 80 tokens/s) |
| 4 | qwen3.5-0.8b | Large full-precision multiplies reuse inputs for more rows and join fewer sums | sent back: Not enough gain: 1.000x at best, and it needs 1.03x on average for the practice programs, or for the model's reading or writing. | reads 0.97x (2733 to 2663 tokens/s), writes 1.00x (80 to 80 tokens/s) |
| 5 | qwen3.5-0.8b | Full-precision multiplies: 16 tokens share each weight read, products add fused. | kept | reads 1.04x (2675 to 2786 tokens/s), writes 1.01x (76 to 76 tokens/s) |
| 6 | qwen3.5-0.8b | Split 32-bit numbers into two 16-bit halves for NVIDIA's matrix units. | sent back: Wrong on CUDA in 1 checks (see checks.py): | not timed |
| 6 | qwen3.5-0.8b | Split 32-bit numbers into two 16-bit halves for NVIDIA's matrix units. | kept | reads 1.19x (2818 to 3362 tokens/s), writes 1.00x (77 to 77 tokens/s) |
| 7 | qwen3.5-0.8b | Writing one token: fold norm sums and gates into the multiplies. | kept | reads 1.00x (3573 to 3573 tokens/s), writes 1.11x (81 to 89 tokens/s) |

**Round 1**

- *The agent reports:* *Share reads in full precision* (`share_reads`, NVIDIA). The layers of a language model multiply 32-bit numbers with 16-bit weights, so matrix units don't fit and plain loops took most of the time. Lanes now stand side by side along a row, and each reuses what it read for up to 4 rows and 8 tokens. Qwen3.5-0.8B reads 2.28x and writes 1.76x faster. The practice programs didn't change: they use 16 bits. An odd number of tokens (19 in the convolution step: 3 old and 16 new) is padded to 20 with `PADTO`, so lanes can still share. It is only done if it adds at most 10% work.
- *Only its guess:* My guess at why, from reading the code and not measured separately: too few reads were under way at once, and weights were read again for every token. That is why it picks 8 or 32 lanes per row by the number of teams.
- *Not tried, or still open:* The limits (256 teams, 4 rows, 8 tokens) are estimates that nobody has tuned. Not tried: rounding the 32-bit side to 16 bits for the matrix units. It could overflow and loses precision. Still open: the Gated DeltaNet steps (many sums in one kernel, so this pass skips them), chunks of 32 tokens that take over 120 s to compile, and Intel.

**Round 2**

- *The agent reports:* *Recurrent attention in one kernel* (`recurrent`, NVIDIA). tinygrad worked out the memory table again from the start for every few tokens. Now 8 lanes share a row, keep it in registers through all tokens and join sums in local memory. Reading went from 1820 to 456 ms for 1,024 tokens (3.99x): about 1.8x at 16 tokens at once, the rest because chunks of 32, 64 and 128 now compile, in 12 to 19 s. With one token at a time it made writing slower (0.97x), so it needs two tokens or more. Reads have to wait for the step before them (`.after(...)`). Sums down columns, as in `gated-deltanet-token`, never matched in the first version.
- *Only its guess:* My guess at why: nothing is worked out twice then, and the old table is first copied by a kernel of its own, because it depends on whether the text just started. Reading that table directly would save the copy, also when reading a prompt. The reason is from reading the code, not measured: tinygrad puts loads as early as it can, so all tokens' keys would fill the registers. Why is not known, and that part was removed. Check "before" against the report: a game made the first run look like 7x.
- *Not tried, or still open:* Not tried.

**Round 3**

- *The agent reports:* *Attention scores over a growing memory* (`growing_length` + `share_reads`, NVIDIA). When heads share keys and the length is a variable, tinygrad leaves `position // length` in every read, which hides the loops from all passes. Cancelling it lets `share_reads` plan the 32-bit `q @ k`. A variable number of rows is rounded up to 16: extra rows repeat the last one, and their stores are switched off. The first try crashed only in the real model (`failed to render MULACC`), after all checks passed. With more than 3 loops over teams tinygrad multiplies sizes, and code that launches kernels can't do `variable * 4 + 32`. Putting the variable loop first avoids it. The tiny model has one key head, so the checks don't cover shared keys with a growing length. That combination is only timed, its answers are not compared: run `models.py --weights` to check.
- *Only its guess:* Qwen3.5-0.8B reads 1.21x faster (2194 to 2655 tokens per second); writing 1.02x may be noise. Practice programs don't change. No time was measured per kernel, so how much each part helps is not known.
- *Not tried, or still open:* Still open: `weights @ v` over a growing length (about 5% of reading before this change). There the sum itself has the variable length, and `share_reads` leaves it alone.

**Round 4**

- *The agent reports:* Nothing accepted. Three changes to `share_reads` (NVIDIA) for large multiplies, judged on reading Qwen3.5-0.8B. *A lane takes 8 rows instead of 4* (with 8 tokens): 1.016x, the only gain, measured once and so close to noise. *Teams of 128 lanes that share rows or tokens in a core's cache, plus tokens as the fastest loop over teams*: 0.97x. Both were handed in together, so it's unknown which one hurt. *4 lanes per row instead of 8, to join fewer sums, on top of the 8 rows*: 0.97x, so it lost about 4% against 8 rows alone.
- *Only its guess:* No time per kernel was measured, so every reason below is a guess. It halves the reads of 32-bit inputs, so those reads are probably not the main limit.
- *Not tried, or still open:* Not tried: 16 tokens by 4 rows (reads weights half as often), and `recurrent` (16% of reading).

**Round 5**

- *The agent reports:* *16 tokens share each weight read, and products are added with one fused instruction each* (`share_reads`, NVIDIA). Reading Qwen3.5-0.8B went from 383 to 367 ms for 1,024 tokens (1.04x). Writing is 1.01x, which could be noise. The practice programs didn't change speed. Both changes were handed in together, once, and no kernel was timed alone. So it's unknown which one helped, and 1.04x is not far above the 1.03x limit. I expected much more from halving the weight reads.
- *Only its guess:* Together with round 4 (halving the reads of the other input gave 1.016x), my guess is that memory reads are no longer the main limit of these multiplies. A real loop over tokens would test that guess.
- *Not tried, or still open:* Converting 16-bit weights to 32 bits, addresses and too few teams at once (more registers per lane) are untested suspects. Not tried: `recurrent` (13% of reading). It writes out all 128 tokens as one long line of code, which may not fit the chip's instruction cache.

**Round 6**

- *The agent reports:* *32-bit times 16-bit on the matrix units* (`two_halves`, NVIDIA). Each 32-bit number is split into two 16-bit ones, scaled by its token's largest number, so nothing is simply rounded to 16 bits. Reading Qwen3.5-0.8B went from 363 to 305 ms for 1,024 tokens (1.19x), in chunks of 128. Writing and the practice programs are unchanged: they have no such multiply with 16 or more tokens. Small chunks got slower (one run each, against earlier runs): 16 tokens took 937 -> 1306 ms and 32 took 599 -> 722. 64 was about equal. Answers that aren't finite are worked out again in a 32-bit loop that normally runs zero times. The first try crashed on a number times itself: both factors are the same object, so filtering one out removed both. No kernel was timed alone, so what limits it now is unknown.
- *Only its guess:* My guess: both halves cost the same work for few tokens, and there are fewer teams. `share_reads` should probably keep those: try a minimum of 64 tokens. The limits (4 tiles of tokens, 4 of rows, 128 teams) are untuned guesses. The checks probably never run that loop: their infinities and NaNs are in programs this pass doesn't touch. A check with an infinity in a 32-bit input times a 16-bit matrix would test it.

**Round 7**

- *The agent reports:* *Fewer steps per written token* (`one_token`, NVIDIA). Writing Qwen3.5-0.8B went from 396 to 358 ms for 32 tokens (1.11x). Reading and the practice programs kept the same time. Each layer now finds the norm of its input along the way, because sum(w * x / size) = sum(w * x) / size, and gate, sigmoid and up are one kernel. `share_reads` gives sums of equal length one loop. tinygrad gives a sum its own kernel when its answer is spread over a larger shape, or used behind two different reshapes. Working the sum out in the full output shape, with a different number of empty dimensions for each user, keeps it inside. The checks only run the several-sums plan at small sizes (8 lanes per row); the 32-lane one ran only in the timed model, where answers aren't compared.
- *Only its guess:* Why, partly a guess: a token took about 460 kernels, and most do almost nothing. By my count from the report about 96 are gone, so each cost about 12 us. The kernels were not listed again afterwards, so that count and the split between the two tricks are not measured. The report takes the cheapest launch off every kernel, which hides this cost.
- *Not tried, or still open:* Still open for writing: the norms of q and k per head (sums of 128 numbers), and one-token Gated DeltaNet, which still takes many small kernels per layer. `recurrent` skips single tokens because of the extra copy of the old table; reading that table directly might fix it.

## normal

The loop picked the work, wrote the prompts and judged every hand-in. The agents were the user's own coding agent. Steps by a person: 1.

| Round | Working on | Idea | Result | Measured |
|---|---|---|---|---|
| 1 | normal | Skip score blocks that a mask hides, inside the one-kernel softmax. | kept | 1.21x on NVIDIA |

**Round 1**

- *The agent reports:* *Skip masked blocks inside `one_kernel`* (NVIDIA). Causal went from 0.92 to 0.66 ms (1.40x), sliding-window from 0.91 to 0.35 (2.58x), and causal with 1,000 tokens from 1.15 to 0.91 (1.28x). The other programs were 1.00x. `skipping` asks `possible` (moved here from `skip_masked`) whether the mask's formula needs any score of a team's 64 queries by 64 keys. If not, an inner loop runs zero times instead of twice. All lanes decide alike, because the loop has barriers. *0 times infinity must stay NaN.* A small extra kernel notes, per block of 64 keys, whether `v` holds an infinity or NaN, and those blocks still run. So the multiply with `v` is skipped too, not only `q @ k`. The table has one number per head and block, because I expected a single yes or no for all of `v` to be slow to reduce. *How to write it:* make the loop's length `needed.where(2, 0)` and use `pair * 2 + inner` as the step, so every read of keys and values depends on the inner loop and isn't done early. Give `KernelInfo` an empty `Estimates()`, because tinygrad can't count such a loop. It only skips from 256 keys up, in multiples of 64. That limit is untuned.
- *Only its guess:* That is a guess: neither that nor the extra kernel's own time was measured.
- *Not tried, or still open:* *Not tried:* masks that are added (0 or -inf) or read from memory still compute everything. With an added mask, a NaN score stays NaN, so skipping needs a check of `q` and `k` too. Causal still computes 9/16 of its blocks at 1,024 tokens; smaller teams would skip more, but share fewer reads. `normal` is unchanged at about 0.8 ms. The move of `possible` out of `skip_masked` was not run on Intel.
