# Setup

Back to the [README](../README.md).

**Intel driver.** Install the OpenCL loader with `sudo apt install ocl-icd-libopencl1 clinfo`, then the `.deb` files
from [Intel's releases](https://github.com/intel/compute-runtime/releases) as their page describes. `clinfo -l` should
list your GPU. Don't use Ubuntu 24.04's own `intel-opencl-icd` (23.43): on this GPU it crashes even in plain tinygrad.
Tested in a throwaway copy of an Ubuntu 24.04 system, with the loader from `apt` and the files of Intel's release
26.44.40734.8 copied to their usual places, not with the `.deb` installer itself.

**PyTorch and JAX.** `requirements.txt` is for tinygrad only. Each of the others goes into an environment of its own: PyTorch with its CUDA build
([how](https://pytorch.org/get-started/locally/)), or `pip install "jax[cuda13]"`. We tested PyTorch 2.16.0 and JAX 0.12.2. This isn't a package: the
repo's folder has to be on the Python path, and its files have plain names like `models` and `checks`, which can clash with yours.

**Your own chip.** Add its tinygrad name to `DEVICES` in `build.py` and `open_chip` in `compiler.py`. It works right
away in plain tinygrad, and passes join in once you add the chip to their `CHIPS`. Tried with a CPU: it compiled and
ran, but no pass helped, because they are about GPU lanes. A new chip needs its own passes, which is what the agent is
for.

**The agent.** This improves the passes in rounds, without anyone watching. `<command>` starts your coding agent.
[AGENTS.md](../AGENTS.md) has all the ways to bring one:

```
python build.py --improve --agent "<command>" --chip nvidia --rounds 4 --max-tokens 1000000
```

Each round, the loop picks a target, writes a report on it and starts the agent. It checks and times every hand-in,
keeps the passes if they're accepted, and adds the agent's lessons to `lessons.md`. Checks that fail come first. After
that it's the step that still takes the most time.

- **Stopping.** It stops after `--rounds` (4), at `--max-tokens` (1 million), or after 2 rounds in a row without a gain.
  If a round failed because of the loop itself, `python improve.py human <run> "why" --skip <round>` leaves it out of
  that count, and out of nothing else. An agent gets `--minutes` (90) per round.
- **Interruptions.** Run the same command again and it carries on, also in the middle of a round.
- **Results.** `work/loop-nvidia/` has every hand-in, `results.json` and `chart.svg`. `--run <name>` starts a new run.
- **Tokens.** The count is what agents read for the first time plus what they wrote. Text read again from the cache is
  listed apart.
- **Tested.** This way of running was tested with a [scripted agent](../tests/fake_agent.py) only. The way below did the real
  rounds, with Claude Code.
- **With `--agent claude`:** install [Claude Code](https://code.claude.com/docs/en/setup) and sign in with your plan first. The loop
  won't start if an API key is set or Claude Code is signed in some other way, unless you add `--allow-api-billing`. If
  your plan has paid extra usage switched on, a long run could use that too.
- **Quiet GPU.** On NVIDIA it waits while another program, like a game, uses the GPU.

**From inside your own coding agent.** You can also stay in the coding agent you already use, and let it start a new
subagent for each round. Ask it to improve the passes, and point it to [AGENTS.md](../AGENTS.md) if it doesn't find that by itself. The
loop still picks the target, writes the prompt, checks and times the result, and decides when to stop.

```
python loop.py workspace ../loop-copy        # a copy without the programs we keep for the final test
cd ../loop-copy
python build.py --improve --agent harness --chip nvidia --rounds 4
```

Each time you run the last command, it does the next piece of work and prints what to do next.

**A hidden test after each round.** The copy has no held-out programs, so run this from the full repo after an accepted
round, and don't show agents the result: `python evaluate.py --chip nvidia --only correct --held-out --passes
<copy>/passes`.

**A whole language model.** With `--model qwen3.5-0.8b`, the loop tries to make that model read and write faster. It
builds the model with random weights, so there is nothing to download. See [models.py](../models.py). A
change is judged on a long prompt, a short one and writing.

**Questions about an idea (optional).** An agent can ask whether a shortcut is always right, up to three times per round.
Set `ASK_FOLDER` to a folder before you start the loop. Each question gets its own folder there, with a `question.md`.
Whoever answers writes `answer.md`, the text for the agent, and then `answer.json`, such as `{"verdict": "broken"}`. An
answer is advice: the checks and the timing still decide. See [ask.py](../ask.py).

## In your own tinygrad program

Run your program inside `compiler.use`, with this repo's folder on the Python path. Everything that compiles there gets
the passes for your chip:

```python
import compiler

with compiler.use(compiler.saved()):
    answer = attend(q, k, v).realize()
```

To see the time of every kernel for one function, give `build.py` the file, the function and the shape of each input:

```
python build.py mine.py:attend --shapes 1x8x512x64 1x8x512x64 1x8x512x64 --chip nvidia
```

Compare a new program's answers with plain tinygrad's once, by running it without the `with` line too.

## Intel NPU (optional)

[npu.py](../npu.py) runs the same attention programs on the NPU in recent Intel laptops. It hands tinygrad's graph to
Intel's own compiler, OpenVINO, so the passes that write kernels don't apply there. Three
passes are for the NPU, and agents found all of them: [small_changes](../passes/small_changes.py),
[whole_steps](../passes/whole_steps.py) and [softmax_trips](../passes/softmax_trips.py).
[Results](EVALUATION.md#the-rounds-on-an-intel-npu)

```
pip install openvino numpy          # in Python on Windows if you use WSL, which can't see the NPU
export NPU_PYTHON=/mnt/c/<that environment>/Scripts/python.exe     # only in WSL
DEV=CL python npu.py                # check and time the programs, next to each other
DEV=CL python npu.py --check        # the checks that can be translated
python build.py --improve --agent harness --chip npu --rounds 4        # let agents improve the graph
python build.py --improve --agent harness --chip npu --family qwen-gated-deltanet      # the same for a layer of Qwen3.5-0.8B
```

- **Right answers.** All 15 small programs give right answers, tested with OpenVINO 2026.5.1 on a Core Ultra 7 255HX. The
  NPU works in 16 bits throughout, so very large numbers overflow, and it doesn't keep every infinity and NaN.
- **Wrong answers from Intel's compiler.** It got some steps wrong when a table had two leading dimensions, such as batch
  and heads. The translation merges dimensions to avoid that. So trust a new program only after checking it.
- **What counts against a pass.** An answer that is wrong with a pass and right without it. What the NPU gets wrong
  either way is listed apart.
- **Not translated yet.** Sizes that change while a program runs, and memory that is written in place. For
  language models, [npu_lm.py](../npu_lm.py) gets around both: fixed sizes, and memories that go in and come out.
  [How well that works](EVALUATION.md#a-language-model-on-the-npu)
