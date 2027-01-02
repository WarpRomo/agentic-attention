# What we know so far about JAX and XLA

*Working notes that agents in the loop leave for the next agent, in their own words. Their guesses aren't checked, and this isn't the project's documentation.*

Agents get this file. Keep it short: replace what's out of date. Times are for the practice programs, medians of three starts.

**What works, and where**
- *Skip what a fixed mask hides* (`only_visible`, not written in a round). It works the mask out while compiling and cuts the queries into 8 pieces, each with only the keys it can see. On the CPU, sliding window 64.6 to 15.8 ms and causal 40.0 to 29.3. At 512 tokens it gains nothing clear. Not tried: other numbers of pieces.
- **Worked: cuDNN's attention called from a pass** (`cudnn_attention.py`, NVIDIA, 16 bits only). Timed again with XLA's tuning on, normal, causal, window and grouped-query got 1.4 to 1.9x faster than before, and a window given to JAX's own attention 10x. Causal masks and windows use cuDNN's own mask, other masks are added to the scores. JAX's `create_dot_product_attention_backend_config` writes the settings. cuDNN refused the program until the custom call fixed its memory order (`operand_layout_constraints` and the result's layout). Write a space before `{3,2,1,0}`, or `Program` strips it when the next pass reads the text.
- **Infinities, NaNs and huge scores:** a `conditional` runs the old steps if the largest |q|, |k|, |v| are too large, or if a token may see nothing. It passed every check. The three reduces take about 0.02 ms at full size in `look`. I didn't measure what the conditional itself costs: the window takes 0.23 ms, and cuDNN by hand 0.16. `look` doesn't show the kernels inside a conditional.
- **Recognising attention:** `back`, `split` and `forward` give each dimension a name (batch, Q, K, H, D) and follow it through transposes and reshapes, so JAX's own attention is found too. Move the answer's transposes before the conditional (`forward`), because XLA can't remove them across it. `only_visible` still misses JAX's own attention: on the CPU `sliding-window-given` takes 93 ms and `sliding-window` 15. Using these names there is probably the best next step.
- **Not tried:** giving cuDNN the 8 key heads of grouped-query without repeating them (the repeats take about 0.02 ms), 32-bit programs on NVIDIA, and other values than `LEAST` = 128 x 128 scores, which is a guess. Masks that aren't causal or a window were only checked, never timed at full size; for narrow ones `only_visible` might be faster. Sigmoid (1.0 ms) and linear are untouched, because this cuDNN call always does a softmax.

**Good to know**
- `tidy` in `compiler.py` already takes out steps that do nothing. JAX still puts a reshape around a matrix multiply if the batch is 1.
- In 16 bits, JAX sums up a softmax in 32 bits. The CPU programs use 32 bits, the NVIDIA ones 16.
- On the CPU, several steps run at the same time, so their times add up to more than the program takes. Times move by up to 10% between starts.
- XLA tries several ways for each matrix multiply on NVIDIA while compiling. A program with many different sizes can take 10 seconds to compile.
- To use something from `compiler.py` in a pass, write `from xla.compiler import ...`, and not `from compiler`: in the repo's folder that is tinygrad's.
