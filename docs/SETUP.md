# Setup

Back to the [README](../README.md).

**Intel driver.** Install the OpenCL loader with `sudo apt install ocl-icd-libopencl1 clinfo`, then the `.deb` files
from [Intel's releases](https://github.com/intel/compute-runtime/releases) as their page describes. `clinfo -l` should
list your GPU. Don't use Ubuntu 24.04's own `intel-opencl-icd` (23.43): on this GPU it crashes even in plain tinygrad.
Tested in a throwaway copy of an Ubuntu 24.04 system, with the loader from `apt` and the files of Intel's release
26.44.40734.8 copied to their usual places, not with the `.deb` installer itself.

**Your own chip.** Add its tinygrad name to `DEVICES` in `build.py` and `open_chip` in `compiler.py`. It works right
away in plain tinygrad, and passes join in once you add the chip to their `CHIPS`. Tried with a CPU: it compiled and
ran, but no pass helped, because they are about GPU lanes. A new chip needs its own passes, which is what the agent is
for.

**The agent.** `--improve` does one handoff:

```
python build.py causal --chip nvidia --improve
```

It prints a prompt file to give to any coding agent, and waits. The setup test and all four rounds were made this way,
with Claude Opus 5.6 running as subagents of a Claude Code session. `--agent claude` should start Claude Code by
itself, but that hasn't been tried, and it costs money.
