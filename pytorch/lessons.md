# What we know so far about PyTorch

*Working notes that agents in the loop leave for the next agent, in their own words. Their guesses aren't checked, and this isn't the project's documentation.*

Agents get this file. Keep it short: replace what's out of date. Times are for the practice programs.

**What works, and where**
- *Skip what a fixed mask hides* (`skip_hidden`, not written in a round). A mask that only depends on sizes is worked out while compiling. Then PyTorch's FlexAttention skips whole blocks of 128 by 128 tokens, and a causal mask goes to the built-in attention.

**From the round on vision transformers**
- **Matrix multiplies are already at the chip's limit; save what is around them.** Twelve tile shapes in Triton all ran 1024 x 1024 x 4096 in 0.26-0.28 ms, like NVIDIA's library. `fuse_linear` gains from a smaller last tile for leftover rows (`split`) and from adding bias and GELU in the same kernel. With `trim_attention`: 1.08x, 1.23x and 1.13x on the three vit programs. Not tried: fusing the residual add or layer norm, padding in columns.
- **PyTorch's attention pads to 128 tokens both ways.** `trim_attention` uses tiles of 64 and a smaller last one: 0.094 to 0.057 ms for 257 tokens, 0.070 to 0.051 for 8 images of 197. At 1024 tokens there was no gain. `SAVES = 1.2` is a guess between those. If all scores are minus infinity, PyTorch's attention gives 0, so the kernel does too. Not tried: masks, causal, fewer key heads, heads wider than 128.
- **Round where plain code rounds.** Leaving out the 16-bit rounding before the bias was slightly more accurate on average (0.87-0.96x the error). But small vits with random weights are so sensitive that 8 or 9 of 60 seeds got over 1.5x worse, and the first hand-in failed. Casting to 16 bits and back inside the kernel gave the same errors as plain code on all 60 seeds.
- **A temporary pass can test and time kernels during a `look`**, under `unset_fake_temporarily`. Print little: long output loses its middle. Launch kernels directly for timing, as `wrap_triton` outside torch.compile adds about 0.15 ms. Remove it before handing in. Seen, not looked into: our `causal` takes 0.45 ms and the best plain way 0.40, `sliding-window` 0.21 and 0.16. I guess it's the NaN repairs in `skip_hidden`.
- **Keep the usual memory layout,** unless the next step swaps heads and tokens: code can call `.view()` on the answer. And a scale of 0 isn't the same as no scale.

**From the round on sigmoid attention**
- **One kernel for sigmoid attention works** (`fuse_sigmoid`): 1.7x to 2.8x. The time was in writing and reading a score per query and key, not in the math. `attend` launches a Triton kernel with `wrap_triton`; `num_warps=4` can be passed in the call. Tiles of 64 queries by 64 keys took 0.64 ms on `sigmoid`, 128 by 64 took 0.74 (one look each). Not tried: other key tiles, TMA loads, 32-bit inputs, shared key heads without copying them.
- **Skip masked keys with a first and last key per query** (`stretch`). That covers causal, windows and separate texts. Masks with gaps are left alone: not tried. 0 times NaN is NaN, so the kernel visits every key if k or v of that head, or q in that tile, has an infinity or NaN. It tests q by its exponent bits, because I guess (not checked) that the compiler may drop float tests for NaN.
- **In Triton, don't reuse a variable name for another shape around a loop.** It only compiles while the tile sizes happen to be equal. And `look` leaves out the middle of long output, so adding up its kernel times can miss some.

**Good to know**
- A program's inputs come in any order in the graph. Follow the nodes from the answer backwards, and don't count on the order of the placeholders.
- PyTorch's built-in attention gives 0 for a token that sees nothing, and written-out attention gives NaN. A pass that swaps one for the other changes that answer.
- Passes get the sizes as numbers. Another size is another compile, so a pass can work things out for one size.
- PyTorch's fast kernels can give 0 for a token if every key it sees has an infinity or NaN. Written-out attention gives NaN. `no_clean_key` in `skip_hidden` puts that back.
