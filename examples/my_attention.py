"""An attention type that isn't in programs.py, to show how to try your own.

    python build.py examples/my_attention.py:prefix --chip intel \
        --shapes 1x16x1024x64 1x16x1024x64 1x16x1024x64
"""

from tinygrad import Tensor, dtypes


def prefix(q, k, v, shared=128):
    """Every token sees the first `shared` tokens, itself and earlier tokens."""
    scores = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    earlier = Tensor.ones(q.shape[-2], k.shape[-2], dtype=dtypes.bool).tril()
    start = Tensor.arange(k.shape[-2]) < shared
    return (earlier | start).where(scores, -float("inf")).softmax(-1) @ v
