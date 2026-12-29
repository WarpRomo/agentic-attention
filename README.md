# agentic-attention

Compiler passes for attention on Intel and NVIDIA GPUs, written and improved by AI agents. It is built on
[tinygrad](https://github.com/tinygrad/tinygrad).

## How it works

tinygrad compiles Python tensor code into GPU kernels. This project adds 7 passes to its compiler. A pass is a step
that rewrites the program as it is compiled. These ones change how attention is split into kernels, how work is divided
across the GPU, and how memory is read. tinygrad still generates the final code (OpenCL for Intel, PTX for NVIDIA).

To improve the passes:

1. The compiler times each kernel and writes a report on the slowest one.
2. An agent reads the report and edits the passes.
3. The compiler checks that the outputs are correct and times a set of attention programs.
4. A change is kept if the programs get at least 3% faster on average, or the passes get shorter, and no program slows
   down by more than 3%. Otherwise the agent gets the reason and can try again.

The agent is only used to improve the passes. Normal compilation doesn't run an agent or a search.

## Results

Average speedup on 9 attention programs that the agents did not work on (4 new attention types, 5 new sizes):

| Compared with | Intel | NVIDIA |
|---|---|---|
| tinygrad | 2.34x | 2.02x |
| PyTorch | 1.30x | 0.93x |

PyTorch is faster on 6 of the 9 programs on NVIDIA. The numbers are medians of ten runs on two laptop GPUs: the one
built into a Core Ultra 7 255HX, and an RTX 5060. In an earlier run, the two passes we started from gave 1.23x over
tinygrad on Intel and 1.00x on NVIDIA.

![Speedup over tinygrad for each program](results/speed.svg)

[All results and how they were measured](docs/EVALUATION.md)

## Usage

Requires Linux or WSL, Python 3.12, and an Intel or NVIDIA GPU. Intel GPUs also need an
[OpenCL driver](docs/SETUP.md).

```
pip install -r requirements.txt
python build.py causal --chip nvidia     # or --chip intel
```

This compiles causal attention, prints the time of each kernel, and saves the GPU code in `out/`.

To compile your own attention function, give its file, its name and its input shapes:

```
python build.py examples/my_attention.py:prefix --chip intel --shapes 1x16x1024x64 1x16x1024x64 1x16x1024x64
```

To run one round of improvement with an agent:

```
python build.py causal --chip nvidia --improve
```

This writes a prompt for a coding agent and waits for its changes. [More on setup and adding a chip](docs/SETUP.md)

To run the tests:

```
python -m pytest tests                   # set DEV=CL or DEV=CUDA to include the GPU tests
```

## Code

| | |
|---|---|
| [passes/](passes) | The 7 passes ([what each one does](docs/PASSES.md)) |
| [compiler.py](compiler.py) | Connects the passes to tinygrad |
| [improve.py](improve.py) | The agent loop: reports, checks, accepting or rejecting changes |
| [measure.py](measure.py) | Correctness checks and timing |
| [programs.py](programs.py), [held_out.py](held_out.py) | The attention programs used for development and for the final test |
| [history/](history) | The passes after each round |

## Limitations

- Only attention, and only tested on the two GPUs above. A new GPU needs its own passes.
- The passes are tested, not proven correct. In a few overflow cases the output differs from tinygrad's.
- Not everything came from the agent loop. The first two passes, and a step that merged early ideas, were done in a
  separate Claude Code session. That session also chose the 9 test programs, and agents in the loop were given hints
  about where to look.
- On a GPT-2-sized model with random weights, the speedup over tinygrad is 3.1x on Intel and
  1.2x on NVIDIA.

## Related work

[KernelAgent](https://github.com/meta-pytorch/KernelAgent) and
[TLX Agent](https://facebookexperimental.github.io/triton/website/tlx-agent.html) use agents to optimize individual
kernels. Here the agent changes the compiler, so an improvement applies to every program it matches.
[KCert](https://arxiv.org/abs/2612.18795) also has agents write compiler passes, for many more kernels and with proofs.
[Full comparison](docs/PASSES.md#how-it-compares)

## License

Apache 2.0. The code was written with Claude Code.
