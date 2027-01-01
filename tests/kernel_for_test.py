"""A kernel that test_pytorch.py puts into a program"""

import triton
import triton.language as tl


@triton.jit
def add(x, y, out, size: tl.constexpr):
    at = tl.arange(0, size)
    row = tl.program_id(0) * size + at
    tl.store(out + row, tl.load(x + row) + tl.load(y + at))
