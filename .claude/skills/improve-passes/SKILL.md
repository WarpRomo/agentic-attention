---
name: improve-passes
description: Run this repo's improvement loop from your own coding agent. Use when someone asks to improve the compiler passes, run agent rounds, or make attention or a model faster on their GPU.
---

You drive the loop, and a new subagent does each round. The loop decides everything else: the target, the prompt, whether
a change is kept, and when to stop.

1. Make a clean copy, so agents don't come across the held-out programs: `python loop.py workspace <new folder>`. Work
   from there.
2. Run `python build.py --improve --agent harness --chip nvidia --rounds 4 --max-tokens 1000000` (or `--chip intel`).
   For PyTorch or JAX, set `COMPILER=pytorch` or `COMPILER=jax` in step 1, add `--compiler pytorch` or `--compiler jax`
   here, and use the Python that has it installed. JAX also has `--chip cpu`.
   It can take several minutes, then prints what to do next.
3. Start one new subagent with exactly the prompt it prints. Add nothing: no hints, no opinions, no summary of earlier
   rounds. The loop passes lessons on by itself.
4. When the subagent has finished, note its tokens with the command it printed. Give `--transcript` if your harness keeps
   a log of the subagent, and tell the user if it looked at anything hidden.
5. Run the command from step 2 again. Repeat until it says it stopped.

Rules:
- Never write or fix a pass yourself, also not when an agent is stuck. If the loop itself has a bug, fix that in a general
  way and note it: `python improve.py human <run folder> "what you did"`. Do the same for anything that you or the user decide.
- Rounds have used from 150,000 to 2.4 million new tokens by the agent's log. The number your harness reports can be much
  lower, because it leaves out most of what is loaded again after a long wait. Ask the user before you go past the limits
  they gave.
- Read every accepted change before you report it. Passes run in the same process as the checks, so look for code that
  recognises a program or a check instead of a pattern.

If your agent runs on Windows and the loop in WSL, set `AGENT_ON_WINDOWS=1` and `AGENT_PYTHON="wsl python"` (whatever
starts Python in WSL from Windows) when you run step 2. The prompts then have Windows paths.
