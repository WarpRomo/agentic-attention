"""Our passes on a whole small model in JAX: six layers whose tokens see the last 256.

DEV=CPU python xla/example.py         or DEV=CUDA for an NVIDIA GPU

It prints the time of the model with jax.jit and with our passes, and how far each answer is from
one in 64 bits. The weights are random.
"""

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from xla import compiler, programs  # noqa: E402

LAYERS, SIZE, HEADS, WINDOW, TOKENS = 6, 768, 12, 256, 4096


def norm(x):
    x = x - x.mean(-1, keepdims=True)
    return x / jnp.sqrt(jnp.square(x).mean(-1, keepdims=True) + 1e-5)


def layer(weights, x):
    """One layer, written the way most people would."""
    batch, tokens, size = x.shape
    qkv = (norm(x) @ weights["qkv"]).reshape(batch, tokens, 3, HEADS, size // HEADS)
    q, k, v = qkv.transpose(2, 0, 3, 1, 4)
    back = jnp.arange(tokens)[:, None] - jnp.arange(tokens)
    scores = q @ k.mT * q.shape[-1] ** -0.5
    scores = jnp.where((back >= 0) & (back < WINDOW), scores, -jnp.inf)
    y = jax.nn.softmax(scores, axis=-1) @ v
    x = x + y.swapaxes(1, 2).reshape(batch, tokens, size) @ weights["out"]
    return x + jax.nn.gelu(norm(x) @ weights["up"]) @ weights["down"]


def model(weights, x):
    for one in weights:
        x = layer(one, x)
    return x


def ms(way, *args):
    times = []
    for _ in range(12):
        begin = time.perf_counter()
        jax.block_until_ready(way(*args))
        times.append((time.perf_counter() - begin) * 1000)
    return statistics.median(times[2:])


def main():
    at, wide = np.random.default_rng(0), 4 * SIZE
    shapes = dict(qkv=(SIZE, 3 * SIZE), out=(SIZE, SIZE), up=(SIZE, wide), down=(wide, SIZE))
    weights = [
        {k: at.normal(size=s) * s[0] ** -0.5 for k, s in shapes.items()} for _ in range(LAYERS)
    ]
    exact = weights, at.normal(size=(1, TOKENS, SIZE))
    args = jax.tree.map(lambda a: jnp.asarray(a, programs.FLOAT), exact)
    with jax.enable_x64(True):
        exact = np.asarray(jax.jit(model)(*exact))
    for name, way in {
        "jax.jit": jax.jit(model),
        "with our passes": compiler.jit(model),
    }.items():
        off = np.abs(np.asarray(way(*args), "f8") - exact).max()
        print(f"{name:16} {ms(way, *args):8.2f} ms, at most {off:.5f} off")
    print("passes that changed it:", *compiler.fired or ["none"])


if __name__ == "__main__":
    main()
