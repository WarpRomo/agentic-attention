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
