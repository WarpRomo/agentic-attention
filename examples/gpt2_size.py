"""A whole model: GPT-2 small's sizes (12 layers, 12 heads, 768 numbers per token).

    python examples/gpt2_size.py --chip intel --tokens 1024

The weights are random, so it writes nonsense, but it does the same work as the real model. It reads
a prompt and scores the next token, in plain tinygrad and with our passes.
"""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
WORDS, LAYERS, HEADS, WIDTH = 50257, 12, 12, 768


class Model:
    def __init__(self, tokens):
        from tinygrad import Tensor, dtypes

        def weights(*shape):
            return (Tensor.randn(*shape) * 0.02).cast(dtypes.half).realize()

        self.words, self.places = weights(WORDS, WIDTH), weights(tokens, WIDTH)
        self.layers = [
            dict(
                qkv=weights(WIDTH, 3 * WIDTH),
                out=weights(WIDTH, WIDTH),
                up=weights(WIDTH, 4 * WIDTH),
                down=weights(4 * WIDTH, WIDTH),
            )
            for _ in range(LAYERS)
        ]

    def __call__(self, prompt):
        import programs

        x = self.words[prompt] + self.places
        for layer in self.layers:
            q, k, v = (norm(x) @ layer["qkv"]).chunk(3, dim=-1)
            q, k, v = (
                part.reshape(1, -1, HEADS, WIDTH // HEADS).transpose(1, 2) for part in (q, k, v)
            )
            x = x + programs.causal(q, k, v).transpose(1, 2).reshape(1, -1, WIDTH) @ layer["out"]
            x = x + (norm(x) @ layer["up"]).gelu() @ layer["down"]
        return norm(x)[:, -1] @ self.words.T


def norm(x):
    wide = x.float()
    wide = wide - wide.mean(-1, keepdim=True)
    return (wide * (wide.square().mean(-1, keepdim=True) + 1e-5).rsqrt()).cast(x.dtype)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--chip", choices=["intel", "nvidia"], required=True)
    parser.add_argument("--tokens", type=int, default=1024)
    a = parser.parse_args()
    os.environ["DEV"] = {"intel": "CL", "nvidia": "CUDA"}[a.chip]
    import numpy as np
    from tinygrad import Tensor

    import compiler
    import measure
    from evaluate import fast

    compiler.open_chip(a.chip)
    Tensor.manual_seed(0)
    model, passes = Model(a.tokens), compiler.saved()
    prompt = Tensor(np.random.default_rng(0).integers(0, WORDS, (1, a.tokens)).astype("i4"))
    args = [prompt.realize()]
    plain = measure.answer(model, args)
    with compiler.use(passes):
        ours = measure.answer(model, args)
    apart = float(np.abs(plain - ours).max() / np.abs(plain).max())
    ways = {"plain": ([], 0), "ours": (passes, 0)}
    ms = fast({"model": (model, args)}, ways, copies=2)["model"]
    same = bool(plain.argmax() == ours.argmax())
    print(f"{ms['plain'] / ms['ours']:.2f}x. Same next token: {same}. Largest gap: {apart:.2%}")

    path = HERE / "results" / "gpt2-size.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old[f"{a.chip}, {a.tokens} tokens"] = ms | dict(same_next_token=same, largest_gap=apart)
    path.write_text(json.dumps(old, indent=1) + "\n")


if __name__ == "__main__":
    main()
