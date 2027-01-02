# Every idea so far

Written by `python ideas.py`, so don't edit it.

The tables are what the loop measured. Below each one is what the agents wrote,
sorted by its wording. Nobody has checked their guesses.

**Machine:** GPUs: the one built into an Intel Core Ultra 7 255HX, and an NVIDIA RTX
5060 Laptop. NPU: the one in the same Intel chip.

## The first four rounds

The main Claude Code session started each round. Each round had a short note from the session that ran it, saying which weak spot to look at. Round 1 was told that small attention kernels avoid a table of scores in memory, and round 3 was told to trim.

| Round | Working on | Idea | Result | Measured |
|---|---|---|---|---|
| 1 | causal, NVIDIA GPU | Do softmax attention in one kernel, keeping scores in registers. | sent back: Not enough gain: 1.008x on average, and it needs 1.03x. | 1.01x on NVIDIA GPU |
| 1 | causal, NVIDIA GPU | Do softmax attention in one kernel, keeping scores in registers. | kept | 1.63x on NVIDIA GPU |
| 2 | causal, Intel GPU | Skip whole blocks of scores and weights that the mask throws away. | kept | 1.21x on Intel GPU |
| 3 | linear, NVIDIA GPU | Merge overlapping passes, share helpers, and read known masks from their formula. | kept | 1.04x on Intel GPU, 1.05x on NVIDIA GPU |
| 4 | causal-1000-tokens, NVIDIA GPU | Pad uneven matrix multiplies to whole tiles, mask the extra keys | kept | 1.27x on Intel GPU, 1.54x on NVIDIA GPU |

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

The loop picked the work, wrote the prompts and judged every hand-in. The agents were the user's own coding agent. Steps outside the loop: 1.

| Round | Working on | Idea | Result | Measured |
|---|---|---|---|---|
| 1 | broken checks | Leave sizes alone that are only known when the program runs. | kept | 1.00x on Intel GPU, 1.00x on NVIDIA GPU |

**Round 1**

- *The agent reports:* Language models use sizes that are only known when the program runs. tinygrad then puts a formula (`UOp`) in the shape, so `n % 16 == 0` is always False and `if n % 8` crashes. `even_sizes` now leaves such multiplies alone: check `all_int(shape)` first. A loop's `vmax + 1` is only the largest length such a loop can have. `PADTO` only works on loops with a fixed length, so `even_sizes.plan` checks that too.
- *Only its guess:* `one_kernel` used it as the real length, so from reading the code it would have worked on too many keys or queries once the crash was gone. It now leaves these programs alone (`moving`).
- *Not tried, or still open:* Not done: these programs now get tinygrad's plain softmax on NVIDIA. `one_kernel` also skips fixed sizes whose mask or position uses a run-time variable. Passing the variable to the kernel as an argument (`lift_args`) might allow it, but that is untested.

## qwen3.5-0.8b

The loop picked the work, wrote the prompts and judged every hand-in. The agents were the user's own coding agent. Steps outside the loop: 7.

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

The loop picked the work, wrote the prompts and judged every hand-in. The agents were the user's own coding agent. Steps outside the loop: 1.

| Round | Working on | Idea | Result | Measured |
|---|---|---|---|---|
| 1 | normal | Skip score blocks that a mask hides, inside the one-kernel softmax. | kept | 1.21x on NVIDIA GPU |

**Round 1**

- *The agent reports:* *Skip masked blocks inside `one_kernel`* (NVIDIA). Causal went from 0.92 to 0.66 ms (1.40x), sliding-window from 0.91 to 0.35 (2.58x), and causal with 1,000 tokens from 1.15 to 0.91 (1.28x). The other programs were 1.00x. `skipping` asks `possible` (moved here from `skip_masked`) whether the mask's formula needs any score of a team's 64 queries by 64 keys. If not, an inner loop runs zero times instead of twice. All lanes decide alike, because the loop has barriers. *0 times infinity must stay NaN.* A small extra kernel notes, per block of 64 keys, whether `v` holds an infinity or NaN, and those blocks still run. So the multiply with `v` is skipped too, not only `q @ k`. The table has one number per head and block, because I expected a single yes or no for all of `v` to be slow to reduce. *How to write it:* make the loop's length `needed.where(2, 0)` and use `pair * 2 + inner` as the step, so every read of keys and values depends on the inner loop and isn't done early. Give `KernelInfo` an empty `Estimates()`, because tinygrad can't count such a loop. It only skips from 256 keys up, in multiples of 64. That limit is untuned.
- *Only its guess:* That is a guess: neither that nor the extra kernel's own time was measured.
- *Not tried, or still open:* *Not tried:* masks that are added (0 or -inf) or read from memory still compute everything. With an added mask, a NaN score stays NaN, so skipping needs a check of `q` and `k` too. Causal still computes 9/16 of its blocks at 1,024 tokens; smaller teams would skip more, but share fewer reads. `normal` is unchanged at about 0.8 ms. The move of `possible` out of `skip_masked` was not run on Intel.

## gated-deltanet-16

The loop picked the work, wrote the prompts and judged every hand-in. The agents were the user's own coding agent. Steps outside the loop: 7.

| Round | Working on | Idea | Result | Measured |
|---|---|---|---|---|
| 1 | gated-deltanet-16 | Recurrent memory: old table plus short changes, read in one multiply. | kept | 1.11x on Intel NPU |
| 2 | gated-deltanet-token | Scale small inputs before the multiply, not the big table after it. | sent back: Wrong on NPU in 1 checks (see checks.py): | not timed |
| 2 | gated-deltanet-token | Join or shrink multiplies by a number that go through big tables. | sent back: Wrong on NPU in 1 checks (see checks.py): | not timed |
| 2 | gated-deltanet-token | Multiply the short row by a number, not the whole table. | sent back: Not enough gain: 1.000x on average, and it needs 1.03x. | 1.00x on Intel NPU |
| 3 | linear | Give each softmax to Intel's compiler as one native operation. | sent back: Wrong on NPU in 8 checks or more (see checks.py): | not timed |
| 3 | linear | Give each softmax to Intel's compiler as one native operation. | kept | 1.32x on Intel NPU |
| 4 | gated-deltanet-16 | Solve all recurrent columns together with small matrix multiplies, not in turn. | sent back: Something got slower: gated-deltanet-16 on NPU: 0.930x, and the limit is 0.97x. | 0.99x on Intel NPU |
| 4 | gated-deltanet-16 | Check softmax rows with an extra column of ones, not a maximum. | sent back: Wrong on NPU in 1 checks (see checks.py): | not timed |

**Round 1**

- *The agent reports:* *Memory as old table plus short changes* (`small_changes`, NPU, `graph` hook). Gated DeltaNet with 16 tokens went from 10.14 to 6.10 ms (1.66x); the other four programs don't match and stayed the same. After t tokens the table is `fade * old + columns @ rows`. So all readings of the old table are one matrix multiply, and the new table is made once. `follow` walks back through the changes, `readings` finds the sums, `rewrite` builds the replacement. Columns still need earlier columns, so they are worked out one by one, adding each to the later readings. NaN and infinity: 0 times those is NaN, so one matrix multiply for all tokens would leak a later token's NaN into earlier ones. `rewrite` removes odd numbers first and puts NaN back with a second small multiply. Known gap: where an infinite column meets products that all have the same sign, the exact answer is infinity and we give NaN. The checks passed, but I didn't test that case. What the NaN handling costs wasn't measured. It only fires with 2 or more changes, at most half as many as the table's smaller side, and rows divided by their own size (an infinite row would go wrong otherwise). These limits are untuned. Single tokens, tables read down their columns, and 16-bit tables (a cast sits in the sum) are left alone.
- *Only its guess:* My guess is that these 16 small dependent steps are most of the 6.10 ms left; I haven't seen a profile of the new program. `normal` and `causal` take 17 to 20 ms on the NPU and no pass touches them: probably the best next target.
- *Not tried, or still open:* Not tried: solving them in blocks of 4 or 8, or adding up with small matrix multiplies instead.

**Round 2**

- *The agent reports:* *Removing single multiplies by a number doesn't help on the NPU* (nothing accepted). `column * row * c` became `column * (row * c)` in a `graph` pass. `gated-deltanet-token` stayed at 0.62 ms (0.997x), although the report showed three `Multiply` steps as 48% of the time. The other programs didn't match. *Don't move `q @ k * c` around.* Leaving c out until after the maximum (joined with softmax's own number) broke `two-tokens-causal, huge`: off by 366, plain 0.
- *Only its guess:* My guess: the number is applied for free with the step before it, or steps overlap. So don't read the report's shares as time you can save. Aim to remove whole matrix multiplies or trips to memory. Probably Intel's compiler applies c before the scores overflow 16 bits, and without c they do. Scaling q first instead failed one random program with large scores (off by 3.88, plain 1.98), probably from rounding q. Both stopped at the checks, so their speed is unknown. `npu.py` also moves a bare number out of a product again. A `.detach()` around it prevents that. `npu.py` writes it as separate steps, with a multiply before `exp`, and I guess that hides it from Intel's compiler. A pass can't write that operation, so `npu.py` would have to.
- *Not tried, or still open:* *Not tried, for one token:* read the old memory for `k` and `q` in one multiply, then add `(q @ k.T) * change`, as `small_changes` does for many tokens (it needs 2 or more, and skips tables read down their columns). It saves one of two multiplies. The hard part is overflow and infinity: where `max(abs(k)) * change` isn't finite, the answer should mostly be NaN, and an infinite `q` needs its own care. *Not tried, for `normal` and `causal`* (17 and 20 ms, still the biggest target): getting OpenVINO's own Softmax. Also not tried: finding the softmax sum by multiplying with a column of ones instead of `reduce_sum`.

**Round 3**

- *The agent reports:* *Softmax as one native operation* (`native_softmax`, NPU, `graph` hook). `normal` went from 18.0 to 9.4 ms (1.92x), `causal` from 21.4 to 12.4 (1.72x), `linear` from 2.64 to 2.22 (1.20x). The recurrent programs don't match and kept their speed. `softmax(x)` builds the softmax again from possible scores and compares, on any single axis. `UOp(Ops.NATIVE, src=(flat, flat), arg=("softmax", 1))` replaces it. *Intel's softmax answers 0 for a row of only -inf, where NaN is right.* The first hand-in, without protection, failed on that: all-masked rows, and causal and sliding window with an infinity. Now each row's maximum is still worked out, and rows where it isn't finite are multiplied by NaN. The other infinity and NaN checks listed before those did not fail, but the report stops after about 8 failures, so don't assume Intel's softmax handles them alone. *Keep a number per row apart from the table.* `npu.py` only moves it behind the matrix multiply if it is a direct factor of the product, and a reshape in between hides it. So `graph` repeats every movement on `weights` and `fine` separately (`parts`) and multiplies them last. I didn't time the version without this, so its gain is unknown.
- *Only its guess:* Why it is faster (fewer trips to memory) is my guess: I saw no profile of the new program. `causal` is still 3 ms slower than `normal`; I guess that is the mask's `select`.
- *Not tried, or still open:* *Not tried:* dropping the maximum when scores can't all be -inf (what it costs wasn't measured), 3 or 4 dimensions instead of 2 for the softmax, putting the scale `c` or the mask elsewhere, softmax over several axes, and other native operations, such as OpenVINO's whole `scaled_dot_product_attention`.

**Round 4**

- *The agent reports:* *Solving all recurrent columns together is slower on the NPU* (`small_changes`, `rewrite`): `gated-deltanet-16` went from 6.08 to 6.54 ms (0.93x), with right answers. Small matrix multiplies on blocks of 1, 2, 4 and 8 tokens replaced the loop over tokens. 49 `Multiply` became 15, but their time went from 1.68 to 3.01 ms. So fewer steps isn't faster by itself. *Checking softmax rows without a maximum: speed unknown, stopped by a check.* `v` gets a column of ones, so `weights @ v` also adds up each row, and a sum that isn't above 0.5 means NaN (`with_ones` in `not-accepted/native_softmax_ones.py`). It failed 1 check, random program 60415 (`attend`, added mask, infinity in `v`): 3 values were NaN, not infinity. All-masked rows were not reported wrong. *Probable gap in the accepted `native_softmax`*, not tested: a weight below about 6e-8 becomes 0 in 16 bits, and 0 times infinity is NaN. Plain steps divide after the multiply, so they keep it. Run program 60415 with the old pass first. If that fails too, the column of ones isn't the cause. I didn't hand it in again, because new random programs could pass by luck.
- *Only its guess:* I guess the size of the tables counts more, but `improve.py` only gives times per kind of step, so which multiplies grew is unknown. The code is in `try-1`.
- *Not tried, or still open:* *Not tried:* scaling `q` instead of the scores when the scale is a power of two (exact, unlike the earlier try), or joining `old * fade` and the new columns in fewer steps over the full table. One matrix multiply for both would spread an infinity in the old table along its row.

## Repairing broken checks

The loop picked the work, wrote the prompts and judged every hand-in. The agents were the user's own coding agent. Steps outside the loop: 5.

| Round | Working on | Idea | Result | Measured |
|---|---|---|---|---|
| 1 | broken checks | Infinite values stay infinite when weights round to 0 or signs agree | sent back: Wrong on NPU in 1 checks (see checks.py): | not timed |
| 1 | broken checks | Infinite values stay infinite when weights round to 0 or signs agree | sent back: Wrong on NPU in 3 checks (see checks.py): | not timed |
| 1 | broken checks | Infinite values stay infinite when weights round to 0 or signs agree | sent back: Wrong on NPU in 2 checks (see checks.py): | not timed |
| 2 | broken checks | Infinite values stay infinite when weights round to 0 or signs agree | sent back: Wrong on NPU in 1 checks (see checks.py): | not timed |
| 2 | broken checks | Infinite values stay infinite when weights round to 0 or signs agree | sent back: Wrong on NPU in 2 checks (see checks.py): | not timed |
| 2 | broken checks | Infinite values stay infinite when weights round to 0 or signs agree | sent back: Something got slower: normal on NPU: 0.895x, and the limit is 0.97x, causal on NPU: 0.894x, and the limit is 0.97x, gated-deltanet-16 on NPU: 0.966x, and the limit is 0.97x. | 0.95x on Intel NPU |
| 3 | broken checks | Repair infinite values cheaply: check keys themselves, not the score table | kept | 0.96x on Intel NPU |

**Round 1**

- *The agent reports:* *Not accepted, but both broken checks are fixed; start from this mix.* `native_softmax.py` from `try-1` (same in `try-2`) had no failures in either run, and `small_changes.py` from `try-3` had none in its run. The two were never handed in together, and nothing was ever timed, so speed is unknown. Try 3 failed only because I rewrote `native_softmax` to save time. *Tiny softmax weights* (`native_softmax`, `graph`). Weights below 2 ** -14 become 0, and 0 * infinity is NaN. Fix: also sum `v` with equal weights for all keys the mask shows (`visible` reads that from the formula), and use that where it's infinite. *Infinite columns with one sign* (`small_changes`, `graph`). `sign(a) @ sign(b).T` equals the row length only if all products are positive. Intel's compiler turned a 32-bit constant infinity into 65504, and 1 / 0 into 10000. So `rewrite` takes the infinity from the column itself (`top`). NaN as a constant worked. OpenVINO's `sign` and `abs` work through `Ops.NATIVE`. *What broke try 3:* `prefix` with 16 queries and keys stopped with an OpenVINO exception. That mask hides nothing at this size.
- *Only its guess:* `try-1` does a second matrix multiply with the mask, which may slow `causal` (a guess). Gap: a key and its `v` both infinite should give NaN. My guess: its table becomes a constant, and multiplying it with one number per key (`shown * keys` in `repaired`) can't be compiled. The message was cut off, so this isn't confirmed.
- *Not tried, or still open:* Not tried: treating such a mask as no mask, or timing the cheaper version.

**Round 2**

- *The agent reports:* *Not accepted: right but too slow.* The final `passes/` is the first version with no wrong answers in a full check run (one run, 40 random programs). Timed: `normal` 9.01 -> 10.08 ms (0.895x), `causal` 12.48 -> 13.94 (0.894x), `gated-deltanet-16` 6.10 -> 6.31 (0.966x, limit 0.97x). `linear` and `gated-deltanet-token` are unchanged. Start from these files and only make them cheaper. `small_changes.py` is `earlier/3`'s, and needs just a little. *What `native_softmax` adds* (`repaired`, `finite_keys`, `hides_none`): a sum of `v` with equal weights, a flag per key from the first and last 8 rows of the scores, and for masks a small multiply with one number per key. `normal` has no mask and still loses 1.07 ms, `causal` 1.46, so masks aren't the main cost. *Don't let anything read `q @ k` before it's scaled.* My second hand-in did, by accident, for the flag. `two-tokens-causal, huge` was off by 366 (plain 0), the same number as in an older lesson. Reading rows of the scaled, masked scores was fine. Reading `k` itself for the flag is cheaper on paper and was never really tested: `max(abs(k))` per key is a much smaller table than the scores. *Two traps.* tinygrad now broadcasts without `EXPAND`: a repeated factor just has size 1 there, so check `f.shape[axis] == 1` (`varies`). And `prefix` with 16 keys, which stopped OpenVINO in an earlier try, compiled with `never_uniform` (1 for the first key, 0.5 for others).
- *Only its guess:* The rest is a guess: slicing the score table gives it another reader, or the comparisons and `where` on the answer. `earlier/1`'s softmax, without the flag, was never timed. It fails "infinity in the same place of k and v". That fits the guess that a table of one repeated number is the problem, but doesn't prove it. Known gap: in long sliding windows, keys that neither the first nor last 8 rows see aren't repaired.

**Round 3**

- *The agent reports:* *Accepted: every check passes (one run, 40 random programs), at some cost in speed.* Against the broken passes: `normal` 9.47 -> 9.77 ms (0.971x), `causal` 12.59 -> 14.29 (0.880x), `gated-deltanet-16` 6.10 -> 6.31 (0.962x), others unchanged. `small_changes.py` is `earlier/6`'s, untouched. Only `native_softmax.py` is new, also built from `earlier/6`. *Look at the keys, not the scores* (`finite_keys`, `graph` hook). A key counts as finite if the sum of `abs` of its numbers is below 65504 (`Ops.NATIVE` "abs", then `q @ k`'s own sum with the product substituted). `earlier/6` read rows of the score table instead. `repaired` also multiplies by `fine` once, last, not twice. `normal` lost 0.30 ms instead of 1.07, but in different runs. Both changes went in together, so which one helped is unknown. It also covers keys that only the middle rows of a sliding window see. *Masks are now the main cost*: `causal` loses 1.7 ms, no better than `earlier/6` (1.46, another run). What only masks add is `hides_none`: a sum per key, a multiply of the mask with one number per key, and an `&` as large as the answer. *Known gaps, from reasoning, not tested.* If scores differ by more than about 100, a weight is 0 even in 32 bits, so plain gives NaN and we give infinity. If a masked row hides any infinite `v`, or one key has both infinities, a rounded weight still gives NaN. Above 8,192 keys, or if the scores aren't recognised as `q @ k`, nothing is repaired. Hand-ins take about 11 minutes: don't put a 10-minute limit on them.
- *Only its guess:* Which of these is slow is a guess; nothing was profiled.
- *Not tried, or still open:* Not tried: dropping the `&` by putting NaN into `same`, or merging the `sign` and `odd` multiplies in `small_changes`.

## Repairing broken checks

The loop picked the work, wrote the prompts and judged every hand-in. The agents were the user's own coding agent. Steps outside the loop: 3.

| Round | Working on | Idea | Result | Measured |
|---|---|---|---|---|
| 1 | broken checks | Loops of variable length always go first when a kernel has many loops. | sent back: Wrong on CL in 1 checks (see checks.py): | not timed |
| 1 | broken checks | Loops of variable length always go first when a kernel has many loops. | sent back: Wrong on CUDA in 2 checks (see checks.py): | not timed |
| 1 | broken checks | Loops of variable length go first, so shared-head kernels can launch. | kept | 1.00x on Intel GPU, 1.00x on NVIDIA GPU |

**Round 1**

- *The agent reports:* *Not accepted: 3 of the 5 CUDA crashes are fixed, 2 remain* (`cached`, 3 x 4 heads, 1 for keys, 4 new tokens). Speed was never timed. The fixed ones have 8 heads and 2 key heads. Start from `try-1/shared_heads.py`: `try-2`'s wider version is no better. The code that launches kernels can't do `variable * 4 + 16` (`MULACC`). With more than 3 loops over teams, tinygrad multiplies the last ones. `varying_first`, called from `early`, swaps loops of variable length to the front, so only fixed ones are multiplied. *An Intel failure that this change didn't cause*: random program 662705 (`causal`, 320 tokens, size 16, huge) gave NaN for 16 of 245,760 values, in one of two runs of the same passes. OpenCL has no `MULACC`, so the new step doesn't run there.
- *Only its guess:* *The other two crashes have another cause, still unknown.* I guessed those kernels have 4 loops without `shared_heads` splitting one, and ran `varying_first` on every kernel that isn't already planned. The same two checks failed. So look at the kernel before guessing: raise an error in `early` or `code` that shows each loop's `src[0]` when one varies. The checks print the last 300 characters. That costs a hand-in, but I should have spent my second one on it. My guess, not tested: `intel_matmul` multiplies in 32 bits where plain tinygrad overflows in 16, so a score can become +infinity instead of -infinity. Not fixed. Other random programs can pass by luck, so rerun this seed.
- *Not tried, or still open:* *Not tried*: skipping the split in `shared_heads`, or `growing_length`'s cancelling, when a length varies and the kernel isn't in 32 bits. That may avoid the crash at some cost in speed, but `share_reads` needs both for Qwen3.5. Intel is checked first, and a failure there stops the run before CUDA, so that hand-in says nothing about CUDA.

## qwen-layer-1-token

The loop picked the work, wrote the prompts and judged every hand-in. The agents were the user's own coding agent. Steps outside the loop: 4.

| Round | Working on | Idea | Result | Measured |
|---|---|---|---|---|
| 1 | qwen-layer-1-token | Recognise model-style norms in recurrent memory; sigmoid as one native operation | kept | 1.25x on Intel NPU |
| 2 | qwen-layer-1-token | Write norms and softplus with the chip's own operations, fewer dependent steps | sent back: Wrong on NPU in 1 checks (see checks.py): | not timed |
| 2 | qwen-layer-1-token | Find norm sizes with the chip's own abs and divide, fewer dependent steps | kept | 1.18x on Intel NPU |
| 3 | qwen-layer-1-token | Invert the small table between tokens, not a step per token; shorter softplus | sent back: Not enough gain: 0.995x on average, and it needs 1.03x. | 0.99x on Intel NPU |
| 3 | qwen-layer-1-token | Solve all recurrent columns together, with far fewer full-table steps for infinities | sent back: Something got slower: qwen-layer-16-tokens on NPU: 0.907x, and the limit is 0.97x, gated-deltanet-16 on NPU: 0.916x, and the limit is 0.97x. | 0.95x on Intel NPU |
| 3 | qwen-layer-1-token | Merge whole_norm and whole_sigmoid into one pass, same program, fewer lines | kept | 1.00x on Intel NPU |
| 4 | qwen-layer-1-token | Read the old memory once for one token; repair infinities in one multiply | sent back: Something got slower: qwen-layer-1-token on NPU: 0.948x, and the limit is 0.97x. | 0.97x on Intel NPU |
| 4 | qwen-layer-1-token | Add each new column to all later readings; no separate infinity repair | sent back: Wrong on NPU in 2 checks (see checks.py): | not timed |
| 4 | qwen-layer-1-token | Prepare all memory readings in one go: one fades table, fewer steps | sent back: Not enough gain: 0.989x on average, and it needs 1.03x. | 0.99x on Intel NPU |

**Round 1**

- *The agent reports:* *Recognise norms as language models write them* (`small_changes`, NPU, `graph`). `qwen-layer-16-tokens` went from 12.98 to 8.44 ms (1.535x). `divided_by_its_size` rejected Qwen's rows: their norm uses a mean (a multiply and a second `RECIP`), and numbers and reshapes come after it. It now allows multiplies by positive numbers inside, ignores `RECIP` of a number, and looks through constant factors. Both changes were handed in together, once. *Sigmoid as one native operation* (`whole_sigmoid`, NPU, `graph`) is right, but its gain is unproven. `inside` finds `1 / (1 + 2 ** (x * -1 / log(2)))` and `Ops.NATIVE` "sigmoid" replaces it. *Check first whether an existing pass really fires on the model's layer.* The practice program and the model write the same maths differently, and the report's "left it alone" shows it. Compare each condition with `llm/model.py` and `mixin/op.py` in tinygrad's source.
- *Only its guess:* I credit this one because the 1-token layer, which only `whole_sigmoid` can change, hardly moved, but that split is a guess. `qwen-layer-1-token` went from 2.97 to 2.93 ms (1.014x), which may be noise, and `gated-deltanet-16` got 1.002x. So removing small steps barely helps, as an earlier lesson found. If lines matter, test removing this pass. Its name must sort after `small_changes`, whose `positive` looks for the plain steps. My guess is that most of the time goes to fetching about 43 MB of 16-bit weights (counted from their sizes, not measured), which a pass can't shrink without changing answers. The report's 57% for `Multiply` didn't point to savings.
- *Not tried, or still open:* *One token is still open* (2.93 ms). `small_changes` needs 2 or more changes. Not tried: allowing 1, reading the old table for `k` and `q` in one multiply, and handling both reads in the `waiting` loop. I expected little: the similar `gated-deltanet-token` takes only 0.65 ms in total. Not tried: native operations for softplus or the norms, and a new profile of the 16-token layer, so what limits its 8.44 ms is unknown. The first hand-in crashed because of a bug in `npu_lm.py`, now fixed, not because of the passes.

**Round 2**

- *The agent reports:* *Norm sizes with the NPU's own abs and divide* (`whole_norm`, NPU, `graph`, accepted). `qwen-layer-16-tokens` went from 8.61 to 6.83 ms (1.26x), `qwen-layer-1-token` from 2.87 to 2.61 (1.10x). `npu.py`'s `sizes_in_16_bits` rewrites each `sqrt(mean(x * x) + tiny)` after all passes, with abs as six steps. The pass writes that size first, with `Ops.NATIVE` "abs" and "divide", so `npu.py` no longer matches it. So also look at what `npu.py` adds after the passes. *A first version failed one check*: the 16-token Qwen layer was at worst off by 0.0437 (plain 0.0102). It had two more changes: softplus as `max(x, 0) + softplus(-abs(x))` with the native operation, and answers as `small / sqrt(...)` instead of `x * (1 / size)`. I dropped both together, so which one broke it is unknown. I suspect Intel's softplus, because its error would grow with every fade of the memory. No speed was measured. The code is in `try-1`; try one change at a time.
- *Only its guess:* Why it helps is a guess: fewer steps waiting for each other. Abs and divide weren't timed apart.
- *Not tried, or still open:* *Not tried: a lighter `waiting` loop in `small_changes`* (`rewrite`). Each token does abs, a comparison and a `where` only for infinite columns. Adding `parts * column` directly and putting NaN in once, after the loop, would save about 45 steps for 16 tokens. By reasoning only: if each token reads the row it writes, and subtracts what it read, everything two or more tokens after an infinite column is NaN. With adding instead of subtracting that isn't true, so check the sign first. *Also open*: norms without a mean (`x / sqrt(sum(x * x) + tiny)`, as in `gated-deltanet-16`) aren't touched. `npu.py` doesn't scale those, so this pass would add steps there. `exp` is still written as two multiplies and an exp; a native one is untested. The report's `Multiply` (64%) again didn't say where the time was. Counting steps per norm did.

**Round 3**

- *The agent reports:* *Accepted: only a merge, no speedup* (`whole_steps`, NPU, `graph`): `whole_norm` and `whole_sigmoid` in one walk over the graph, 23 lines fewer. It was meant to build the same program, not a faster one. `small_changes` is unchanged. Every program stayed at 1.000x. *Replacing the loop over tokens in `small_changes` gained nothing* (`try-1`, right answers): `qwen-layer-16-tokens` 6.79 -> 6.86 ms, `gated-deltanet-16` 6.33 -> 6.40. All columns are `inverse(1 + L) @ start`, with L tokens x tokens, inverted by joining blocks of 1, 2, 4, 8 (`solve`). It removes over 100 small dependent steps (my count) but adds about 8 small matrix multiplies. Either both cost the same, or neither is the main cost. The same try wrote softplus as `max(x, 0) - log(sigmoid(abs(x)))`: right, but `qwen-layer-1-token` stayed at 2.60 ms. *Fewer steps for infinities was slower* (`try-2`): 7.50 ms against 6.82 (0.907x), and 0.916x on `gated-deltanet-16`. After an infinite column everything later is NaN, so three matrix multiplies and many comparisons can go. It kept the inversion and added a clamp and a sum over `sign(q) * sign(k)`. Which of these cost the time is unknown. It also only fits memories that correct their own row, so other recurrent programs would lose their speedup. *Get a profile of `gated-deltanet-16` or the 16-token layer before touching `small_changes` again.* Counting steps misled me twice, and the report and hand-ins only list steps of the 1-token layer.
- *Not tried, or still open:* Not tried: the infinity rule of `try-2` with the old loop, joining `old @ asked` and `asked @ keys` in one multiply, cheaper `faded` tables, or allowing one token.

**Round 4**

- *The agent reports:* *Nothing accepted; three rewrites of `small_changes` (`rewrite`, NPU, `graph`) gained nothing.* One token (`try-1`): allowing `count == 1`, reading the old table for `k` and `q` in one multiply, with both reads in the `waiting` loop, was slower: `qwen-layer-1-token` 2.59 -> 2.74 ms (0.948x). It saves one full-table multiply and the wait for the new table, but adds fades, sign and infinity steps. *Merging small matrix multiplies is worth nothing* (`try-1`, `multiply_at_once`). The three for infinities in the `later` part became one, with the left tables on the diagonal of a larger one. Answers were right; `qwen-layer-16-tokens` stayed at 6.72 ms (1.000x) and `gated-deltanet-16` at 6.32 (1.001x). One `faded` table for all readings instead of three (`try-3`, 11 lines fewer, right answers) gave 0.979x and 1.003x, so it wasn't accepted. *Putting the answers in the `waiting` loop too was wrong* (`try-2`, not timed). It removes the `later` part (17 lines). All rows were sorted by time with a native `gather`, and each new column was added to all later rows. The 16-token Qwen layer was at worst off by 0.0551 (plain 0.0085), and `tiny-shared` with 13 tokens stopped with an OpenVINO exception, whose text was cut off. *Stop changing `small_changes` without a profile.* `gated-deltanet-16` stayed at 6.31 ms in both timed tries, as it nearly did when an earlier agent replaced the token loop.
- *Only its guess:* My guess is that those cost more. I don't know why the layer lost 2%. `try-3` also changed `same_sign`, and these weren't timed apart. Adding up 16 times in 16 bits, instead of in one matrix multiply, is my guess for the error. The `gather` is my guess for the exception. Neither was tested. So the time is probably in something none of us changed: maybe reading the old table (`old @ asked`), making the new one, or cutting and stacking rows. That is a guess. The hand-in only lists steps for `qwen-layer-1-token`; a report made for `gated-deltanet-16` or `qwen-layer-16-tokens` would settle it.
- *Not tried, or still open:* Not tried: one token without the generic fade tables. Also not tried: timing `whole_steps` without its sigmoid half, to save lines.

## cache-8-tokens-all-heads

The loop picked the work, wrote the prompts and judged every hand-in. The agents were the user's own coding agent. Steps outside the loop: 1.

| Round | Working on | Idea | Result | Measured |
|---|---|---|---|---|
| 1 | cache-8-tokens-all-heads | Cut up kernels over partly filled tables; skip needless checks of v. | kept | 11.82x on Intel GPU, 1.00x on NVIDIA GPU |

**Round 1**

- *The agent reports:* *Don't look through `v` for a few new tokens* (`skip_masked`, `graph`, Intel). Finding infinities read all of `v` on one team: 54 of 64 ms, where plain tinygrad takes 9.65 in total. A mask over a long memory hides almost nothing when few rows are new. Now it needs a fixed length and at least `ROWS` = 32 rows. *Cut up kernels over partly filled tables* (`growing_table`, `plan`, Intel). `growing_length` now also runs on Intel, and cancels divisions so the loops are visible. Then the length is rounded up to 16 and `intel_matmul.cut` does the rest. Scores of `cache-8-tokens` took about 0.3 ms in a look; with all heads the old kernel took 5.6. *Keep block reads when a sum is rounded up*: clamp the row number, so the read is always valid, and zero the number afterwards with -0.0. With +0.0, tinygrad's `where_on_load` moves the condition into the read, and block reads stop. `block_reads.even` looks through the clamp.
- *Only its guess:* That limit is a guess, not tuned. With the next change, in one hand-in: 5.2x, 6.1x, 19x and 32x on the four cache programs (67.6 to 2.15 ms with all heads). NVIDIA is unchanged. *Not measured or tried*: the softmax maximum and sum now share a row between lanes on Intel too (`neighbours.rounded_up`), but I never saw their times. Looks leave out the middle of long output. Untried: one kernel for the whole softmax, and two columns per lane for `weights @ v`.
