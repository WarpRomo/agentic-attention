# For coding agents

How to run this repo's improvement loop from your own coding agent. Use it when someone asks to improve the compiler passes, run agent
rounds, or make attention or a model faster on their chip.

The loop is plain Python. It picks the target, writes the prompt, checks and times each hand-in, and decides when to stop. An agent only
edits passes. There are three ways to bring one, all with `python build.py --improve --agent ...`:

| `--agent` | Who starts the agent | |
|---|---|---|
| `"<command>"` | The loop | Runs your command in the round's folder, with the prompt as its last argument |
| `wait` | You | The loop prints the path of a prompt and waits for the hand-in |
| `harness` | You, with a new subagent for each round | The loop prints the next step and ends. Made for working inside a coding agent |

`claude` is short for a command that starts Claude Code with limited rights.

**Tested:** Claude Code did all real rounds, started by hand or with `harness`. `"<command>"` was tested with a [scripted agent](tests/fake_agent.py), and `wait` hasn't
had a real round. No other coding agent has been tried.

## Rounds with your own subagents

1. Make a clean copy, so agents don't come across the held-out programs: `python loop.py workspace <new folder>`. Work
   from there.
2. Run `python build.py --improve --agent harness --chip nvidia --rounds 4 --max-tokens 1000000` (or `--chip intel`).
   For PyTorch or JAX, set `COMPILER=pytorch` or `COMPILER=jax` in step 1, add `--compiler pytorch` or `--compiler jax`
   here, and use the Python that has it installed. JAX also has `--chip cpu`.
   It can take several minutes, then prints what to do next.
3. Start one new subagent with exactly the prompt it prints. Add nothing: no hints, no opinions, no summary of earlier
   rounds. The loop passes lessons on by itself.
4. When the subagent has finished, note its tokens with the command it printed. Give `--transcript` if your harness keeps
   a log of the subagent, and tell the user if it looked at anything hidden. The log has to be in Claude Code's format.
5. Run the command from step 2 again. Repeat until it says it stopped.

## Rounds with a command

Do step 1 first. The loop can't keep an agent from reading files, so it should work in the copy. Then, for example:

```
python build.py --improve --agent "my-agent --some-option" --chip nvidia --rounds 4 --max-tokens 1000000
```

To stop at a token limit, the loop has to know what the agent uses. It reads Claude Code's JSON output. Any other agent, or a small
script around it, can print a line like this after each step. Without one, use `--max-tokens 0`, and limit the time with `--minutes`.

```
{"type": "tokens", "new": 1234, "cache_reads": 5000}
```

`new` is what the agent read for the first time or wrote, and `cache_reads` what it read again from a cache.

## Rules

- Never write or fix a pass yourself, also not when an agent is stuck. If the loop itself has a bug, fix that in a general
  way and note it: `python improve.py human <run folder> "what you did"`. Do the same for anything that you or the user decide.
- Rounds have used from 150,000 to 2.4 million new tokens by the agent's log. The number your harness reports can be much
  lower, because it can leave out most of what is loaded again after a long wait. Ask the user before you go past the limits
  they gave.
- Read every accepted change before you report it. Passes run in the same process as the checks, so look for code that
  recognises a program or a check instead of a pattern.

If your agent runs on Windows and the loop in WSL, set `AGENT_ON_WINDOWS=1` and `AGENT_PYTHON="wsl python"` (whatever
starts Python in WSL from Windows) when you run step 2. The prompts then have Windows paths.
