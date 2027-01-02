"""Kernels that other people made for the same job, for measure.py --rivals. Agents don't get this.

triton-sigmoid 0.1.2 (MIT, https://pypi.org/project/triton-sigmoid) has to be on PYTHONPATH.
It picks the fastest of about 12 settings on its first call. It wants tokens before heads, and our
programs have them the other way around. So there are two ways: its own function, which copies the
inputs into that order, and its kernel called directly, which can read them where they are.
"""

from functools import partial

import programs


def triton_sigmoid(q, k, v, causal):
    from triton_sigmoid import sigmoid_attention

    args = (x.transpose(1, 2) for x in (q, k, v))
    return sigmoid_attention(*args, is_causal=causal, sigmoid_bias=-4.0).transpose(1, 2)


def triton_sigmoid_direct(q, k, v, causal):
    import torch
    from triton_sigmoid.sigmoid_triton_dense import sigmoid_attention_fwd_op

    bias = torch.full((len(q),), -4.0, device=q.device)
    scale = torch.tensor(q.shape[-1] ** -0.5, device=q.device)
    args = (x.transpose(1, 2) for x in (q, k, v))
    return sigmoid_attention_fwd_op(*args, bias, None, scale, causal).transpose(1, 2)


def rivals(fn):
    """{name: program} of the ways to write fn with somebody else's kernel"""
    if fn not in (programs.sigmoid, programs.sigmoid_causal):
        return {}
    causal = fn is programs.sigmoid_causal
    return {
        "triton-sigmoid": partial(triton_sigmoid, causal=causal),
        "triton-sigmoid, no copies": partial(triton_sigmoid_direct, causal=causal),
    }
