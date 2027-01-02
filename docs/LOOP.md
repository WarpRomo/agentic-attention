# What the rounds taught us about the loop

One entry per run: what we wanted to find out, what happened, and what we changed in the system because of it. Speeds are in
[EVALUATION.md](EVALUATION.md), and the agents' own notes for each other are in [lessons.md](../lessons.md). The question is
written down before a run starts. Newest first.

**Steps outside the loop** are fixes and decisions that no agent in the loop made. Claude Code made most of them, under Ritik's
direction. The logs in [results/](../results) call them `human_steps`, and the passes from before the loop are in `history/1-by-hand`.
Both are old names.

## A review of accepted passes

- **Question:** what do the checks miss in passes that the loop has accepted?
- **Eight faults in four passes.** An agent read the PyTorch and JAX code and wrote programs of its own. Six gave a wrong answer, a wrong type or an
  error while compiling, one crashed in the user's next step, and one stopped the whole process. Two of the passes were written in the loop, one in
  the loop with a gap in code around it, and one directly.
- **All were programs that no check had:** a mask that comes in as an input, a bias of one number, a write through `out=` or `inplace=True`, autocast. Our
  random programs vary sizes and numbers, and hardly vary how something is written. *Changed:* a check for each, with variations, that fails on the old passes.
- **The first repairs missed cases too.** A second agent tried to break them, and five more ways to write into a tensor got through, because we had listed
  the ways by hand. *Changed:* we no longer list them. Each step is tried out on tensors without numbers, and PyTorch's own operators say what they change.
- **The repairs only make passes do less.** They leave such programs alone. Four faults in `skip_hidden` are [still
  open](PYTORCH.md#known-faults). What that costs in speed is a task for later rounds.
- **The judge had a gap too.** A check that couldn't run, for example with a full memory, was left out without a word. *Changed:* it runs again alone. If it
  still can't, the hand-in waits and isn't accepted. Every result names what was skipped.
- **New random programs found one more,** in `cudnn_attention`: a softmax written by hand overflows to NaN with large scores, and cuDNN's doesn't. We had checked
  that program only with ordinary numbers and infinities. *Changed:* it's checked with large and huge ones too, and the pass leaves it alone.
- **Some random programs weren't valid,** so they were skipped every time. *Changed:* the generators only make valid ones.
- **A repair is now compared with the same code without passes.** Before, it had to keep up with the fastest way by hand, although somebody who switches
  a broken pass off gets the plain code.
- **Steps outside the loop:** all of this. Claude Code wrote the repairs directly.

## A round in JAX

- **Question:** can an agent close the gap to NVIDIA's own kernel in a compiler that it can only change from the outside?
- **Mostly, and with that kernel.** The loop picked a sliding window on NVIDIA, 15 times slower than cuDNN called by hand. The agent wrote a pass that
  finds attention in ordinary code and calls cuDNN. It was accepted on the first hand-in. The practice programs got 1.65x faster on average, and are
  now at 0.96x of JAX at its best ([all numbers](JAX.md#speed)). XLA once had a pass like it, and dropped it in 2025.
- **The prompt gave the way.** It says that a pass may call the libraries that JAX calls, and the fastest versions by hand were in its folder.
- **The loop's speedup was wrong.** It said 3.1x. Our checks switch XLA's tuning off to compile faster, and the timing inherited that. It slowed XLA's
  kernels and not cuDNN's. *Changed:* only the checks run untuned. We timed the pass from before and the new one again, in three starts each.
- **The checks ran in the wrong place.** The new pass imported `compiler`, which in the JAX folder is ours for JAX, and from the repo's folder is the one for
  tinygrad. *Changed:* a test now uses the passes the way a user does.
- **Steps outside the loop:** fixing that import and the timing.
- **Cost:** [The log](../results/jax-round.json) still has the wrong times. 350,004 new tokens of a limit of 1 million, and 162,860 as reported.

## A round for the KV cache

- **Question:** one of our passes helps some programs and slows down others. Can an agent remove the slowdown and keep the gain?
- **It can, in one round.** The loop picked the program with the largest slowdown, and its report showed that one step took 84% of the time.
  The agent saw that this step only served a safety check, and worked out when the check can pay off.
- **Timing the right programs was enough.** The loop needed no new kind of help, only four programs that show the problem. An agent can't
  fix what the loop doesn't time.
- **It went further than the slowdown.** With the check gone, it also made lanes share their reads in a partly filled table. That is why the
  result is faster than plain tinygrad, not just equal.
- **An agent can't tell a slow check from a stuck one.** Its hand-in waited 58 minutes for the GPU and printed nothing. It did the right
  thing and reported that. *Changed:* a hand-in now says every few minutes that it's waiting, and for how long.
- **Steps outside the loop:** choosing these programs, and ending the run after one round because the question was answered.

## Measuring before a KV cache round

- **What it should teach us:** is there a problem worth a round, before an agent starts?
- **What we found:** our own passes make several new tokens up to 9 times slower on the Intel GPU
  ([numbers and cause](PASSES.md#with-a-kv-cache)). `skip_masked` searches the whole table for infinities and NaN first.
- **What it says about the system:** "nothing got slower" only covers the programs that the loop times. It checked that programs with a
  cache give right answers, but timed none of them.
- **What we changed:** four programs with a cache are now timed (`--family cache`). And whatever a round works on, the loop also times
  every other timed program whose code a pass changes.
- **Would that have caught it?** We let the loop compare the Intel passes without and with `skip_masked`, as if it were new. Causal
  attention gets 1.62x faster and a sliding window 2.80x, but 8 new tokens in a cache run at 0.40x (grouped heads) and 0.16x
  (separate). The limit is 0.97x, so the loop would have sent it back.
- **A step outside the loop:** finding this.

## A round on vision transformers in PyTorch

- **Question:** is anything left for a pass when NVIDIA's library does 86% of the work?
- **Yes, around the library.** The agent tried twelve tile shapes for the multiply itself, and none was clearly faster. Then it saved padding, and
  trips to memory for the bias and the GELU. Whole models got 1.08x to 1.29x faster than PyTorch at its best (`max-autotune` wasn't timed then), accepted with the second hand-in
  ([the log](../results/pytorch-vision.json)).
- **The first hand-in was too exact.** It left out a rounding step. That was a bit better on average, but small models with random weights
  are so sensitive that some answers moved far away. The agent found this with 60 random models, and put the rounding back.
- **The checks had gaps.** Reading the accepted passes, we found two mistakes: `.view()` right after attention crashed, and a scale of 0 was
  taken for no scale. New checks for these two passes then found a third, one rounding too many with `nn.Linear`, and a new random program
  an old one in `skip_hidden`, which gave NaN for 32-bit causal attention with an infinite key. *Changed:* over 500 new checks.
- **The judge was wrong too.** It compared 16-bit answers with an exact answer that wasn't rounded to 16 bits, so it refused an infinity where
  that is right. And near that limit NVIDIA's library gives wrong NaNs itself. *Changed:* the exact answer is rounded first, and where the library is
  wrong, the same steps done exactly count.
- **Steps outside the loop:** repairing the four mistakes, each in a few lines. The times are from after the repair.
- **Waiting less works.** The round used 539,343 new tokens of a limit of 1 million. The agent came back from a long wait 3 times, not 11.

## The first round in PyTorch, on sigmoid attention

- **Question:** does the loop work on a compiler it wasn't built for? And can an agent bring a whole kernel of its own into PyTorch, under
  the same checks?
- **What the agent saw:** three kernels. One multiplied `q` and `k` and wrote every score to memory (0.51 ms), one did the sigmoid and the mask
  (0.36 ms), and one multiplied with `v` (0.28 ms).
- **Both work.** The loop picked the target, wrote the prompt, checked, timed and decided as it does for tinygrad. On the three practice programs
  the agent's pass is 1.8x to 2.8x faster than the best of PyTorch's own ways (as it is, `torch.compile`, or a fast kernel called by hand; `max-autotune` wasn't timed then), accepted with its third hand-in ([the log](../results/pytorch-sigmoid.json)).
- **New random programs found an old mistake.** The first hand-in failed one. The agent showed that the mistake was there before its change, in
  `skip_hidden`: where every key that a token sees is infinite, it gave a number in place of NaN. All our fixed checks had missed it.
- **The loop then rewarded the wrong thing.** The agent repaired it, and its repair made masked attention 5 to 12% slower. The loop compared that
  with the speed of the wrong version and sent it back. So the agent took the repair out again. *Changed:* when a check fails, the loop
  tries it with the passes from before too. If they fail as well, the agent hears that, gets one more hand-in, and may spend time on the
  repair, but only in programs that the repaired pass works on.
- **Steps outside the loop:** repairing `skip_hidden` afterwards, and adding 254 checks, most of them for the new pass. It passed
  them unchanged.
- **Waiting costs tokens.** The round used 2.0 million new tokens, over its limit of 1.5 million. The agent itself reported 184,783. About 1.8 million
  were its own conversation, written to the cache again each time it came back from a wait of more than five minutes. That happened 11 times, partly
  because another job of ours hung and had the GPU for an hour. *Changed:* the agent's log is what counts, a watcher stops the agent at the
  limit while it works, and the prompt says to wait for the end of a job and not to look in between.

## NPU softmax, with questions

- **Question:** during its own work, does an agent ask whether an idea is right, and does it act on the answer? The
  prompt says that it can ask and how. Nobody tells it to.
- **It asks, and it acts.** The agent asked four times. In one round, an agent changed its compiler pass twice because of the answers,
  and its final version was accepted. Both answers came from simulated 16-bit numbers. When we ran the two examples on the chip afterwards,
  neither went wrong there.
- **So the answers were stricter than the chip.** The NPU stops a result that is too large at 65,504, where the simulation makes it
  infinity. *To change:* run an example on the chip by itself, and show the agent both.
- **The checks missed a program.** A random program that the round never saw didn't compile with the accepted pass: one head with an added mask.
  *Changed:* four checks for it.
- **An error without a reason is hard to repair.** The second agent only knew that Intel's compiler had stopped. Two tries to keep the speed
  failed with the same error, and the third leaves those programs alone. That is right, and it gives up their speedup.
- **Changed just before the first agent:** when an answer is wrong on the NPU, the check also runs the same operations on
  the CPU. That way an agent can tell a mistake in its formula from what 16 bits and the translation to the chip do to it.
- **Help from outside the loop:** the example in the prompt had two measured facts about the chip, how exact its `exp` is and below which size a
  number becomes 0. The second was too broad: a single `*`, `+` or `-` keeps small numbers. Finding which
  programs didn't compile, writing their checks and ending after one round were steps outside the loop too.

## Two repair rounds for what the breaking agents found

- **Question:** does the whole way work, from an agent's find to a check, and from a failed check to a fixed pass? The repairing
  agent gets the failed checks and no other help. Their comments in `checks.py` do explain what goes wrong, as for all checks.
- **It works.** Two agents repaired all of it, each with its first hand-in, and no timed program or model got slower. The first repaired the
  overflow on both GPUs and one crash. The second repaired the other crash.
- **A repair reaches as far as its checks.** The first agent wasn't told about the second crash, and its repair didn't cover it. One
  example from the breaking agent became six variations, and four of them crashed.
- **The checks found more than the breaking agents did:** the overflow also happened on the Intel GPU, in `intel_matmul`.
- **The checks still missed something.** The exact version of `two_halves` came out of earlier rounds and passed every check. Then we asked
  [agentic-compute-proofs](https://github.com/WarpRomo/agentic-compute-proofs) for an input where it's clearly less exact than plain
  tinygrad. It named three, and on the GPU they gave just the numbers it predicted
  ([the limit](PASSES.md#the-passes)). The public version before had these three right, so the repair of a large fault brought in a small one.
  *Not changed:* we list it as a limit, because it hardly touches a real model.
- **Much of the timing proved nothing.** Both repairs left the models' code as it was, and the loop still started them up to 31
  times to time them. *Changed:* it now compares the code first and stops if it's the same.
- **Nothing may run next to a timing.** With one program compiling on another core, writing took 8% longer, and with our checks running 23%.
  Two quiet runs differed by 1.5%. *Changed:* when the loop looks for the best chunk size, two models compile side by side first, and are then
  timed one by one. Times that decide about a change still come from one model at a time, because the first of a pair was up to 9% slower.
- **A check can be wrong too.** For programs in 32 bits it took plain tinygrad's answer as the exact one. One random program with very large
  numbers failed, 9.57 apart. In 64 bits, plain tinygrad was off by 6.58 and ours by 2.99, so it was only rounding. *Changed:* on NVIDIA
  such a case is now compared with the 64-bit answer, and a small planted fault in it still has to be caught.
- **Steps outside the loop:** turning the finds into checks, and one comment in `two_halves` that promised too much.

## A second agent that looks for wrong answers, on `recurrent`

- **Question:** does such an agent also find something in a pass where we don't know of a fault? `recurrent` is the largest pass
  that the last four rounds changed, and all our checks pass with it.
- **What would teach us something:** a find means our checks miss more than large numbers. If all its tries come out right, that
  says where it looked, not that the pass is right.
- **Its first try crashes the compiler,** where plain tinygrad runs. The pass puts the answers and the overwriting of the
  old memory into one kernel. The program also uses the answers to look something up in the old memory, which then would have
  to run both before and after that kernel. This became a check, with variations.
- **Its fifth try found a second kind of the same crash:** an input is overwritten between two tokens, and the joined kernel needs it
  both before and after. The agent repairing the first kind doesn't know about this one. So it shows whether that repair
  is general.
- **In all: five tries, two crashes.** A third find was normal rounding by our new rule, which its copy of the tool didn't have yet:
  two numbers of 1e9 cancel, and small ones next to them get lost. In another try plain tinygrad failed too, so it didn't
  count, and one came out right.
- **What both agents together say:** 1.5 and 4.8 minutes of reading the code found what about 500 checks per chip didn't. Both
  found a real fault with their first try. That's two agents and two passes, so an example, not a rate.
- **What it read,** by its transcript: only its folder, tinygrad's source and the output of its own commands.

## An agent that looks for wrong answers, first trial

- **Question:** can an agent find a fault by itself that we only found by reading? It gets the published `two_halves`,
  which has one, and isn't told so.
- **What would teach us something:** if it finds that fault, or others, such an agent can look at every new pass. If it finds
  nothing, its tries show where it looked instead.
- **It found the fault with its first try.** It read the pass and the checks, and wrote a layer where one number per
  token is 1e13 and the weights skip it. The answers were wrong for all six draws, and plain tinygrad's were right. It had
  worked out the cause from the code: next to such a number, both 16-bit halves of the others round to 0.
- **Its second try found a fault that nobody knew:** the pass reorders a product of three factors, which can overflow where
  plain tinygrad doesn't.
- **In all: three tries, two real faults.** The third try also counted, and we published it as a fault for a short while. It
  was normal rounding: with an offset of 1e6, 32-bit products can't say more, and plain tinygrad was only exact because each row
  just subtracts two numbers. *Changed:* an error no longer counts if moving the inputs by one unit of rounding changes the
  answer about as much.
- **It found a weak spot in our tool too:** for 32-bit programs, the "exact" answer was worked out the same way as plain tinygrad's.
  *Changed:* this tool now uses 64 bits for it on NVIDIA.
- **A fault of our own, found before it started:** in our trial run, a case with a typo in its own inputs counted as a find.
  *Changed:* mistakes of the case itself no longer count, and a test checks that.
- **Could it have read about the fault?** No, by its full transcript. The public README and docs warn about
  it, but its folder has neither, nor the lessons or git history. It opened only its own folder and tinygrad's source,
  and didn't use the web. No comment or check it got names the fault.
- **Help it did have:** we picked the pass and told it to look only there. An existing check with one large number, 1e5 in
  every token, is close to the fault. So this tests finding a fault in a given pass, not finding out which pass has one.

## Eight rounds on the gap to llama.cpp, on an NVIDIA GPU

- **Question:** what does the loop do with a gap that no single kernel explains?
- **Right on all our checks, and still wrong.** Round 5 made `two_halves` faster by looking at fewer numbers, and passed
  everything. Reading the code showed that it lost the small numbers next to large ones that the weights skip. The version
  before had the same fault with even larger numbers. No check had such numbers.
  *Changed:* four checks with skipped large numbers. When checks change, the loop now tests its newest passes again and starts
  with a repair.
- **The first repair only fixed the case we showed.** It passed with one large number, and failed with many.
  *Changed:* a new check comes with variations, so that fixing the example isn't enough.
- **We find such faults too late, by reading.** *Changed:* [breaker.py](../breaker.py), an agent that only looks for wrong
  answers. Its finds become checks. The entry above is its first trial.
- **One model is too few, and three starts are too few.** The loop only timed Qwen3.5-0.8B. On a model that no agent saw, short
  prompts looked 4% slower after rounds 1 to 4. With eight starts they were 3% faster.
  *Changed:* a second model with other sizes is timed too, and may not get slower. We added it before we knew that the slowdown
  wasn't real, and keep it, because the loop couldn't have noticed a real one.
- **A pass can quietly do nothing.** In round 3 the new code didn't run at the size it was made for, because the pass fell
  back to the old code. The agent noticed from a speedup of exactly 1.000x.
  *Changed:* its unfinished work goes to the next agent, who solved it.
- **Our own work looked like a game.** The loop waits while another program uses the GPU. Work that had just ended still
  showed for a moment, so it gave up its turn, and then waited for quiet that never came. Jobs hung for over an hour.
  *Changed:* it allows a few seconds for that, and only judges while it has the GPU to itself. It also lets others have a
  turn between the steps of a hand-in.
- **A mistake outside the loop.** An edit that should have added two checks failed, and the next round started without them. It was
  stopped after about a minute and doesn't count. *Changed:* nothing in the code. Read the job before starting an agent.
