# What we know so far about PyTorch

Agents get this file. Keep it short: replace what's out of date. Times are for the practice programs.

**What works, and where**
- *Skip what a fixed mask hides* (`skip_hidden`, not written in a round). A mask that only depends on sizes is worked out while compiling. Then PyTorch's FlexAttention skips whole blocks of 128 by 128 tokens, and a causal mask goes to the built-in attention.

**From the round on sigmoid attention**
- **One kernel for sigmoid attention works** (`fuse_sigmoid`): 1.7x to 2.8x. The time was in writing and reading a score per query and key, not in the math. `attend` launches a Triton kernel with `wrap_triton`; `num_warps=4` can be passed in the call. Tiles of 64 queries by 64 keys took 0.64 ms on `sigmoid`, 128 by 64 took 0.74 (one look each). Not tried: other key tiles, TMA loads, 32-bit inputs, shared key heads without copying them.
- **Skip masked keys with a first and last key per query** (`stretch`). That covers causal, windows and separate texts. Masks with gaps are left alone: not tried. 0 times NaN is NaN, so the kernel visits every key if k or v of that head, or q in that tile, has an infinity or NaN. It tests q by its exponent bits, because I guess (not checked) that the compiler may drop float tests for NaN.
- **In Triton, don't reuse a variable name for another shape around a loop.** It only compiles while the tile sizes happen to be equal. And `look` leaves out the middle of long output, so adding up its kernel times can miss some.

**Good to know**
- A program's inputs come in any order in the graph. Follow the nodes from the answer backwards, and don't count on the order of the placeholders.
- PyTorch's built-in attention gives 0 for a token that sees nothing, and written-out attention gives NaN. A pass that swaps one for the other changes that answer.
- Passes get the sizes as numbers. Another size is another compile, so a pass can work things out for one size.
- PyTorch's fast kernels can give 0 for a token if every key it sees has an infinity or NaN. Written-out attention gives NaN. `no_clean_key` in `skip_hidden` puts that back.
