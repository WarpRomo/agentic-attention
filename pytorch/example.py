"""Our passes on a whole small model: six layers whose tokens see the last 256.

python pytorch/example.py

It prints the time of the model as it is, with torch.compile, and with our passes, and how far
each answer is from one in 32 bits. The weights are random.
"""

import copy
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytorch.compiler as ours  # noqa: E402


class Block(nn.Module):
    """One layer, written the way most people would."""

    def __init__(self, size, heads, window):
        super().__init__()
        self.heads, self.window = heads, window
        self.before, self.between = nn.LayerNorm(size), nn.LayerNorm(size)
        self.qkv, self.out = nn.Linear(size, 3 * size), nn.Linear(size, size)
        self.mlp = nn.Sequential(nn.Linear(size, 4 * size), nn.GELU(), nn.Linear(4 * size, size))

    def forward(self, x):
        batch, tokens, size = x.shape
        qkv = self.qkv(self.before(x)).view(batch, tokens, 3, self.heads, size // self.heads)
        at = torch.arange(tokens, device=x.device)
        back = at[:, None] - at[None]
        mask = (back >= 0) & (back < self.window)
        y = scaled_dot_product_attention(*qkv.permute(2, 0, 3, 1, 4), attn_mask=mask)
        x = x + self.out(y.transpose(1, 2).reshape(batch, tokens, size))
        return x + self.mlp(self.between(x))


def ms(model, x):
    times = []
    for _ in range(24):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        model(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - begin) * 1000)
    return statistics.median(times[4:])


@torch.no_grad()
def main():
    ours.open_chip("nvidia")
    torch.manual_seed(0)
    model = nn.Sequential(*[Block(768, 12, 256) for _ in range(6)]).cuda().eval()
    x = torch.randn(1, 4096, 768, device="cuda")
    exact = model(x)
    model, x = model.half(), x.half()
    ways = {
        "as it is": model,
        "torch.compile": torch.compile(copy.deepcopy(model)),
        "torch.compile, max-autotune": torch.compile(copy.deepcopy(model), mode="max-autotune"),
        "with our passes": ours.compile(copy.deepcopy(model)),
    }
    for name, way in ways.items():
        off = (way(x) - exact).abs().max().item()
        print(f"{name:27} {ms(way, x):7.2f} ms, at most {off:.4f} off")
    print("passes that changed it:", *ours.fired or ["none"])


if __name__ == "__main__":
    main()
