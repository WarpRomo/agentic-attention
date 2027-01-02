"""How answers and times are judged. Only numbers in here, so it's the same for every compiler.

An answer is compared with the exact one and with the one from plain code, without passes:

- Each value has to be the same kind (a number, NaN, infinity or minus infinity) as the exact answer
  or the plain one. They only disagree when 16 bits overflow, and then the exact one is fine too.
- The numbers have to be about as close to the exact answer as the plain ones are, both at worst
  and typically.
"""

import time

import numpy as np


def kinds(x):
    """0 for a number, 1 for NaN, 2 for infinity, 3 for minus infinity."""
    return np.select([np.isnan(x), np.isposinf(x), np.isneginf(x)], [1, 2, 3])


def wrong(ours, plain, exact):
    """What is wrong with our answers, or None."""
    ours_kind, plain_kind, exact_kind = kinds(ours), kinds(plain), kinds(exact)
    bad = (ours_kind != plain_kind) & (ours_kind != exact_kind)
    # Where plain code is off by more than the whole number, NaN is no worse.
    ordinary = (plain_kind == 0) & (exact_kind == 0)
    far = np.zeros(bad.shape, bool)
    far[ordinary] = np.abs(plain[ordinary] - exact[ordinary]) > np.abs(exact[ordinary])
    bad &= ~(far & np.isnan(ours))
    if bad.any():
        i = int(bad.argmax())
        return f"{bad.sum()} of {bad.size} values: {ours[i]}, not {plain[i]} (exact: {exact[i]})"
    both = (ours_kind == 0) & (exact_kind == 0)
    fine = both & (plain_kind == 0)
    if not both.any():
        return None
    # 16 bits always round a bit, so allow a little more than the error without passes.
    for name, size in (("at worst", lambda x: np.abs(x).max(initial=0)), ("typically", typical)):
        error, plain_error = (size(ours[both] - exact[both]), size(plain[fine] - exact[fine]))
        if error > 1.5 * plain_error + 1e-3 * size(exact[both]) + 1e-3:
            return f"{name} off by {error:.3g}, and without passes by {plain_error:.3g}"
    return None


def typical(x):
    return float(np.sqrt(np.mean(x.astype("f8") ** 2))) if x.size else 0.0


def wrong_row(ours, plain, exact, length):
    """A row that is more than 1% off, where plain code isn't nearly as far off."""
    rows = [x.astype("f8").reshape(-1, length) for x in (ours, plain, exact)]
    size = np.sqrt((rows[2] ** 2).mean(1))
    fine = np.isfinite(np.stack(rows)).all((0, 2)) & (size > 1e-30)
    off, plain_off = (np.sqrt(((x - rows[2])[fine] ** 2).mean(1)) / size[fine] for x in rows[:2])
    bad = (off > 0.01) & (off > 20 * plain_off)
    if not bad.any():
        return None
    i = int(np.argmax(np.where(bad, off, 0)))
    text = f"{bad.sum()} of {len(size)} rows are off, one by {off[i]:.2g} of its size"
    return f"{text}, and without passes by {plain_off[i]:.2g}"


def explained(ours, exact, moved, length):
    """Is no row further off than the exact answer moves when the inputs move a bit?"""

    def per_row(x):
        return np.sqrt((x.reshape(-1, length) ** 2).mean(1))

    off, moves = per_row(ours - exact), np.max([per_row(x - exact) for x in moved], axis=0)
    return bool((off <= 4 * moves + 1e-30).all())  # NaN and infinity are never fine


def too_often(ours, plain, exact):
    """Rounding makes a few draws far off, and a fault most of them. So look at the middle draw."""
    at_worst = [
        [np.abs(x - e).max() for x, e in zip(all_, exact, strict=True)] for all_ in (ours, plain)
    ]
    error, plain_error = (float(np.median(x)) for x in at_worst)
    if error > 3 * plain_error + 1e-6 * typical(np.concatenate(exact)):
        return f"in most draws off by {error:.3g} or more, and without passes by {plain_error:.3g}"
    return None


def take_turns(runs, versions, copies=1, warm_up=1.5, rounds=12):
    """Time every version of a program. Returns {name: ms} and {name: speedup over the first}.

    runs: {(version, copy): a function that runs it once and returns its ms}.
    A laptop GPU keeps changing its clocks, so versions take turns, run by run, and we compare runs
    right next to each other. What ran just before matters too, so each one runs once untimed before
    it is timed, and the order is new in every round. The middle copy of a version counts.
    """
    every = [runs[name, copy] for copy in range(copies) for name in versions]
    warm = time.time() + warm_up
    while time.time() < warm:
        every[-1]()
    times = np.zeros((rounds, len(every)))
    for turn in times:
        for i in np.random.permutation(len(every)):
            every[i]()
            turn[i] = every[i]()
    times = times.reshape(rounds, copies, len(versions))
    ms = np.median(np.median(times, axis=0), axis=0)
    speedup = np.median(np.median(times[..., :1] / times, axis=0), axis=0)
    return tuple(dict(zip(versions, x.tolist(), strict=True)) for x in (ms, speedup))
