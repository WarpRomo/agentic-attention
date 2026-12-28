You are improving a small compiler for attention. It turns attention written in tinygrad into GPU code. Find something slow in the code it makes, and fix it with a **pass**: a small, general rule the compiler applies on its own from then on.

**The chip:** {chip}
**Your angle:** {angle}. Other agents have other angles. If you find something much bigger, take that.

Your folder is `{folder}`. It holds copies to read and play with:
- `compiler.py`: what a pass is and where it plugs in. Read this first.
- `passes/`: the passes we already have. They stay on, and yours is added to them.
- `lessons.md`: what earlier agents learned. Read it second.
- `programs.py`: the attention programs you practise on. `measure.py`: how they are timed.

tinygrad's source is in `~/ac/tinygrad` (read only). `tinygrad/codegen/__init__.py` shows the order of its steps, and `codegen/opt/` how it plans loops.

How to work:
1. Look at the code the compiler makes and how long each kernel takes. `DEBUG=2` prints times, `DEBUG=4` prints the code. Work out where the time goes before changing anything.
2. Look up the chip's or language's documentation when you are unsure. Don't rely on memory.
3. Write your pass in `new_pass.py`, and the idea in `idea.txt` as one plain line of at most 12 words.
4. Run `python {here}/agents.py try {folder}`. It checks the answers on every program, with small and odd sizes too, then times them with and without your pass. It takes a few minutes, and waits if another agent is using the GPU. Use a timeout of 10 minutes, and run it again if it was cut off while waiting.
5. You have {tries} tries, failed ones included. For quick looks of your own, run things in your folder with `DEV={device} CACHELEVEL=0`. Wrap them in `flock {here}/work/gpu.lock` so nobody's timing is disturbed, and keep each under a minute.

Rules:
- **One pass, one trick, and general.** It must recognise a pattern in the code, never a program's name, an exact size or a kernel's name. It will be tested on attention programs and sizes you haven't been given. Don't go looking for them.
- Answers must stay right for every input. If the trick isn't safe somewhere, the pass must leave that code alone.
- Someone should be able to read it in a minute. Aim for under 60 lines. Start with a docstring in plain words: what it does, and why that is faster. Set `CHIPS = ["{device}"]`.
- Write only in your folder. Don't change tinygrad, install anything, or publish anything.

When you're done or out of tries, write `lesson.md`: at most 5 short bullets on what worked, what didn't and why.
