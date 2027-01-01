# What we know so far about PyTorch

Agents get this file. Keep it short: replace what's out of date. Times are for the practice programs.

**What works, and where**
- *Skip what a fixed mask hides* (`skip_hidden`, not written in a round). A mask that only depends on sizes is worked out while compiling. Then PyTorch's FlexAttention skips whole blocks of 128 by 128 tokens, and a causal mask goes to the built-in attention.

**Good to know**
- A program's inputs come in any order in the graph. Follow the nodes from the answer backwards, and don't count on the order of the placeholders.
- PyTorch's built-in attention gives 0 for a token that sees nothing, and written-out attention gives NaN. A pass that swaps one for the other changes that answer.
- Passes get the sizes as numbers. Another size is another compile, so a pass can work things out for one size.
