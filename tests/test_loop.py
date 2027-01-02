"""The loop, with a fake agent and made-up timings. Needs no GPU and no tokens."""

import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import ideas  # noqa: E402
import improve  # noqa: E402
import loop  # noqa: E402
import models  # noqa: E402


@pytest.fixture(autouse=True)
def own_lock(tmp_path, monkeypatch):
    """So the tests don't wait for a real run that is using the GPU."""
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "gpu.lock"))


FAKE = f"{sys.executable} {HERE / 'tests' / 'fake_agent.py'}"
START = """
import sys
sys.path[:0] = [{here!r}, {here!r} + "/tests"]
from pathlib import Path
import fake_agent, improve, loop, models
models.try_sizes, improve.busy = fake_agent.fake_models, lambda: None
loop.profile_model = lambda *_: [[s | dict(count=2) for s in steps] for _ in range(2)]
loop.POLL = 0.05
steps = [dict(name="softmax", ms=5.0, passes=[], code="")]
found = {{"causal": dict(plain=20.0, steps=steps), "linear": dict(plain=40.0, steps=steps)}}
loop.profile = lambda *_: found
improve.can_open = lambda chip: chip == "CUDA"
def wrong(chip, passes, seed, enough=None):
    return 200, ["causal: off by 3"] * ("BROKEN" in (Path(passes) / "a.py").read_text())
improve.check_on = wrong
improve.time_on = lambda *_: ({{"causal": dict(plain=20.0, before=20.0, after=20.0)}}, None)
work = Path({work!r})
run = loop.Run(work / "work" / "run", "CUDA", work / "passes", work / "lessons.md", {model!r})
loop.improve_passes(run, {agent!r}, {rounds}, {max_tokens}, {minutes}, "memory", None, None)
"""


@pytest.fixture
def start(tmp_path):
    """start(plan, limits) runs the loop in its own process, like a user would."""
    (tmp_path / "passes").mkdir()
    (tmp_path / "passes" / "a.py").write_text('CHIPS = ("CL", "CUDA")\n# speed 1.0\n')
    (tmp_path / "lessons.md").write_text("# What we know\n")

    def go(plan=None, rounds=9, max_tokens=0, minutes=5, wait=True, agent=None, model=None):
        if plan is not None:
            (tmp_path / "plan").write_text("\n".join(plan))
        fill = dict(here=str(HERE), work=str(tmp_path), rounds=rounds, max_tokens=max_tokens)
        fill |= dict(agent=agent or f"{FAKE} {tmp_path / 'plan'}", minutes=minutes, model=model)
        command = [sys.executable, "-c", START.format(**fill)]
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        if not wait:
            return process
        output = process.communicate(timeout=60)[0]
        path = tmp_path / "work" / "run" / "results.json"
        return output, json.loads(path.read_text()) if path.exists() else None

    go.folder = tmp_path
    return go


def until(true, seconds=20):
    end = time.time() + seconds
    while not true():
        assert time.time() < end, "it took too long"
        time.sleep(0.05)


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_it_runs_by_itself_and_keeps_only_what_is_accepted(start):
    output, found = start(["broken 1.01 2.0", "1.5 broken 2.01", "nothing"])
    total = found["total"]
    assert found["stopped"] == "2 rounds in a row brought nothing", output
    assert (total["rounds"], total["rounds_accepted"]) == (3, 1)
    assert (total["tries"], total["tries_accepted"]) == (6, 1)
    assert total["sent_back"] == {"wrong answers": 2, "too little gain": 2, "slower": 1}
    assert [r["speed_after"] for r in found["rounds"]] == [2.0, 2.0, 2.0]
    assert "speed 2.0" in (start.folder / "passes" / "a.py").read_text()
    assert "I did broken 1.01 2.0" in (start.folder / "lessons.md").read_text()
    lessons = (start.folder / "lessons.md").read_text()
    assert "Make it 2.01. (too little gain, " in lessons
    assert "Make it 1.5. (slower, " in lessons  # not only the last hand-in
    assert len(found["human_steps"]) == 1
    assert (start.folder / "work" / "run" / "chart.svg").exists()


def test_a_target_that_did_not_work_goes_to_the_back_of_the_line(start):
    found = start(["nothing", "nothing"])[1]
    assert [r["target"] for r in found["rounds"]] == ["causal", "linear"]


def test_it_counts_tokens_once_and_lists_cache_reads_apart(start):
    total = start(["2.0"], rounds=1)[1]["total"]
    assert total["tokens"] == 1500 and total["cache_reads"] == 10_000
    assert total["tokens_exact"] and total["dollars_estimate"] == 0.5


def test_any_agent_can_say_what_it_used(tmp_path):
    line = {"type": "tokens", "new": 1000, "cache_reads": 50}
    (tmp_path / "log").write_text(f"hello\n{json.dumps(line)}\n{json.dumps(line)}\n")
    used = loop.tokens_in([tmp_path / "log"])
    assert (used["tokens"], used["cache_reads"], used["known"]) == (2000, 100, True)


def test_an_agent_on_another_model_has_to_stop(tmp_path):
    log = tmp_path / "log"
    usage = {"input_tokens": 10, "output_tokens": 5}
    message = {"id": "a", "model": "claude-sonnet-5-6", "usage": usage}
    log.write_text(json.dumps({"type": "assistant", "version": "2.1", "message": message}) + "\n")
    assert loop.made_with([log]) == {"models": ["claude-sonnet-5-6"], "versions": ["2.1"]}
    assert loop.stop_because(log, 100, "claude-sonnet-5-6") is None
    assert "not claude-opus-5-6" in loop.stop_because(log, 100, "claude-opus-5-6")
    assert "limit" in loop.stop_because(log, 15)


def test_it_stops_after_the_rounds_and_can_be_given_more(start):
    found = start(["2.0", "3.0", "4.0"], rounds=2)[1]
    assert found["stopped"] == "2 rounds done" and found["total"]["rounds"] == 2
    found = start(rounds=3)[1]
    assert found["total"]["rounds"] == 3 and found["rounds"][-1]["speed_after"] == 4.0


def test_the_token_limit_stops_an_agent_halfway(start):
    began = time.time()
    found = start(["2.0", "spend"], max_tokens=50_000)[1]
    assert found["stopped"] == "the token limit is reached" and time.time() - began < 30
    assert "token limit" in found["rounds"][1]["reason"]
    assert not found["total"]["tokens_exact"]  # it never gave its totals
    assert found["rounds"][0]["accepted"]


def test_an_agent_that_does_not_count_tokens_only_runs_without_a_limit(start):
    assert "doesn't say" in start(max_tokens=1000, agent="true")[1]["stopped"]
    assert "2 rounds in a row" in start(max_tokens=0, agent="true")[1]["stopped"]


def test_agents_that_hang_or_die_are_rounds_without_a_gain(start):
    found = start(["hang", "die"], minutes=0.02)[1]
    assert found["stopped"] == "2 rounds in a row brought nothing"
    reasons = [r["reason"] for r in found["rounds"]]
    assert "was stopped after" in reasons[0] and "without an accepted" in reasons[1]
    pid = int((start.folder / "work" / "run" / "handoff-01" / "agent.pid").read_text())
    assert not alive(pid)


@pytest.mark.parametrize("how", [signal.SIGKILL, signal.SIGTERM])
def test_it_carries_on_after_a_crash(start, how):
    process = start(["2.0", "broken hang", "3.0", "nothing", "nothing"], wait=False)
    second = start.folder / "work" / "run" / "handoff-02"
    until(lambda: (second / "tries.jsonl").exists())
    os.kill(process.pid, how)
    process.wait()
    pid = int((second / "agent.pid").read_text())
    assert alive(pid) == (how == signal.SIGKILL)  # after a hard kill the agent is still there
    found = start()[1]
    assert not alive(pid)
    kept = found["rounds"][1]
    assert kept["accepted"] and kept["sessions"] == 2 and len(kept["tries"]) == 2
    assert found["total"]["rounds"] == 4 and len(found["human_steps"]) == 2
    assert [r["speed_after"] for r in found["rounds"]] == [2.0, 3.0, 3.0, 3.0]
    assert "speed 3.0" in (start.folder / "passes" / "a.py").read_text()


def test_a_crash_while_saving_the_passes_is_repaired(start):
    start(["2.0"], rounds=1)
    (start.folder / "passes" / "a.py").write_text("half a fi")
    (start.folder / "work" / "run" / "installing").touch()
    start(rounds=1)
    assert "speed 2.0" in (start.folder / "passes" / "a.py").read_text()


def test_it_does_not_overwrite_passes_that_someone_changed(start):
    start(["2.0"], rounds=1)
    (start.folder / "passes" / "a.py").write_text("mine")
    assert "Start a new run" in start(rounds=2)[0]
    assert (start.folder / "passes" / "a.py").read_text() == "mine"


def test_only_one_loop_per_run(start):
    process = start(["hang"], wait=False)
    until(lambda: (start.folder / "work" / "run" / "handoff-01" / "agent.pid").exists())
    assert "already running" in start()[0]
    process.terminate()
    process.wait()


def test_broken_checks_come_first_and_a_repair_needs_no_gain(start):
    (start.folder / "passes" / "a.py").write_text('CHIPS = ("CL", "CUDA")\n# BROKEN\n')
    found = start(["broken 1.0", "nothing", "nothing"])[1]
    assert [r["target"] for r in found["rounds"]] == [
        "broken checks",
        "causal",
        "linear",
    ]
    assert found["broken_at_start"] == {"CUDA": 1}  # and not CL, which can't be opened here
    assert found["rounds"][0]["accepted"]
    prompts = [
        (start.folder / "work" / "run" / f"handoff-0{i}" / "prompt.md").read_text() for i in (1, 2)
    ]
    assert "First job: repair" in prompts[0] and "First job: repair" not in prompts[1]


def test_the_next_repair_gets_every_repair_that_was_sent_back(start):
    """One may have fixed what another broke."""
    (start.folder / "passes" / "a.py").write_text('CHIPS = ("CL", "CUDA")\n# BROKEN\n')
    start(["broken broken", "1.0", "nothing"], rounds=3)
    folders = [start.folder / "work" / "run" / f"handoff-0{i}" for i in (1, 2, 3)]
    assert [(f / "earlier").exists() for f in folders] == [False, True, False]
    said = [(folders[1] / "earlier" / x / "sent-back.md").read_text() for x in "12"]
    assert all("Make it broken." in x for x in said)
    assert (folders[1] / "earlier" / "2" / "a.py").exists()
    assert "`earlier/`" in (folders[1] / "prompt.md").read_text()


def test_a_repair_may_cost_speed_but_not_be_slower_than_plain_tinygrad(monkeypatch, tmp_path):
    for name, speed in (("before", 3.0), ("passes", 2.0)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.py").write_text(f'CHIPS = ("CUDA",)\n# speed {speed}\n')
    monkeypatch.setattr(improve, "check_all", lambda chips, *_, **__: {c: (1, []) for c in chips})
    for after, broken, kind in (
        (10, ["CUDA"], "accepted"),
        (25, ["CUDA"], "slower"),
        (10, [], "slower"),
    ):
        times = {"causal": dict(plain=20.0, before=5.0, after=float(after))}
        monkeypatch.setattr(improve, "time_well", lambda *_, t=times: (t, None, [t]))
        (tmp_path / "job.json").write_text(
            json.dumps(dict(chip="CUDA", chips=["CUDA"], broken=broken))
        )
        assert improve.judge(tmp_path)["kind"] == kind


def test_a_repair_is_measured_by_the_same_code_and_not_by_the_best_by_hand(monkeypatch, tmp_path):
    for name in ("before", "passes"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.py").write_text(f'CHIPS = ("CUDA",)\n# {name}\n')
    monkeypatch.setattr(improve, "check_all", lambda chips, *_, **__: {c: (1, []) for c in chips})
    job = dict(chip="CUDA", chips=["CUDA"], broken=["CUDA"])
    (tmp_path / "job.json").write_text(json.dumps(job))
    for after, kind in ((6.0, "accepted"), (9.0, "slower")):
        times = {"causal": {"same code": 8.0, "plain": 4.0, "before": 5.0, "after": after}}
        monkeypatch.setattr(improve, "time_well", lambda *_, t=times: (t, None, [t]))
        assert improve.judge(tmp_path)["kind"] == kind


def test_an_old_mistake_is_not_the_agents_fault(monkeypatch, tmp_path):
    """A random program fails with the passes from before too: one more try, as a repair."""
    for name in ("before", "passes"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.py").write_text(f'CHIPS = ("CUDA",)\n# {name}\n')
    job = dict(chip="CUDA", chips=["CUDA"], tries=3)
    (tmp_path / "job.json").write_text(json.dumps(job))
    old, new = "random program 7 (x: y): ", "causal, nan: "
    found = {"passes": [f"{old}3 of 9 values: 0, not nan", f"{new}2 of 9 values: 1"]}
    found["before"] = [f"{old}4 of 9 values: 0, not nan"]
    monkeypatch.setattr(improve, "check_on", lambda _, passes, *a, **b: (2, found[passes.name]))
    record = improve.judge(tmp_path)
    assert record["kind"] == "wrong answers"
    assert record["wrong_before"] == {"CUDA": ["random program 7 (x: y)"]}
    assert "one more hand-in" in record["reason"]
    after = json.loads((tmp_path / "job.json").read_text())
    assert (after["tries"], after["broken"]) == (4, ["CUDA"])
    assert after["found_late"] == ["CUDA"]
    again = improve.judge(tmp_path)  # only once
    assert "wrong_before" not in again and "one more hand-in" not in again["reason"]
    assert again["checks"]["first_random_program"] == after["seed"]


def test_an_old_mistake_excuses_only_what_its_repair_touches(monkeypatch, tmp_path):
    import loop

    for name in ("before", "passes"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.py").write_text(f'CHIPS = ("CUDA",)\n# {name}\n')
    job = dict(chip="CUDA", chips=["CUDA"], broken=["CUDA"], found_late=["CUDA"])
    (tmp_path / "job.json").write_text(json.dumps(job))
    monkeypatch.setattr(improve, "check_all", lambda chips, *_, **__: {c: (1, []) for c in chips})
    monkeypatch.setattr(improve, "undisturbed", lambda timing, chip=None: timing())
    times = {"causal": dict(plain=20.0, before=5.0, after=6.0)}
    monkeypatch.setattr(improve, "time_well", lambda *_: (times, None, [times]))
    for at_work, kind in ((["a"], "accepted"), (["another"], "slower")):
        steps = {"causal": dict(steps=[dict(passes=at_work)])}
        monkeypatch.setattr(loop, "profile", lambda *_, s=steps: s)
        assert improve.judge(tmp_path)["kind"] == kind


def test_an_agent_is_stopped_by_what_its_log_says(tmp_path):
    usage = dict(input_tokens=5, cache_creation_input_tokens=900, output_tokens=95)
    line = dict(type="assistant", message=dict(id="m", usage=usage))
    (log := tmp_path / "log.jsonl").write_text(json.dumps(line) + "\n")
    assert "STOP THE AGENT: 1,000" in improve.watch(tmp_path, log, 1000)
    (tmp_path / "lesson.md").write_text("- x")
    (tmp_path / "decision.json").write_text('{"accepted": false}')
    assert "decided" in improve.watch(tmp_path, log, 2000)


def test_a_late_hand_in_cannot_change_a_decision(tmp_path):
    (tmp_path / "job.json").write_text("{}")
    improve.finish(tmp_path, dict(accepted=False, reason="out of time"))
    improve.finish(tmp_path, dict(accepted=True, reason="Accepted."))
    assert improve.decision(tmp_path)["reason"] == "out of time"


@pytest.fixture
def no_keys(monkeypatch):
    for name in loop.BILLED:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("name", loop.BILLED)
@pytest.mark.parametrize("agent", ["claude", "my-agent"])
def test_it_refuses_to_start_with_an_api_key(monkeypatch, no_keys, name, agent):
    monkeypatch.setenv(name, "x")
    with pytest.raises(SystemExit, match=name):
        loop.refuse_surprise_bills(agent, allowed=False)
    loop.refuse_surprise_bills(agent, allowed=True)


@pytest.mark.parametrize(
    "method, problem",
    [("claude.ai", None), ("api_key", "not a Claude plan"), ("none", "sign in")],
)
def test_it_asks_claude_code_how_it_is_signed_in(monkeypatch, no_keys, method, problem):
    class Done:
        stdout = json.dumps(dict(authMethod=method))

    monkeypatch.setattr(loop.shutil, "which", lambda _: "claude")
    monkeypatch.setattr(loop.subprocess, "run", lambda *_, **__: Done)
    if problem is None:
        return loop.refuse_surprise_bills("claude", allowed=False)
    with pytest.raises(SystemExit, match=problem):
        loop.refuse_surprise_bills("claude", allowed=False)


def test_claude_code_may_not_read_the_held_out_programs():
    command = loop.command_for("claude")
    assert f"Read(/{HERE}/held_out.py)" in command[command.index("--disallowedTools") :]
    assert command[-1] == "--"


def test_a_harness_can_run_the_agents(start):
    """Each call does the next bit of work, and says which prompt to give to a new subagent."""
    folder = start.folder / "work" / "run" / "handoff-01"
    output = start(rounds=1, agent="harness")[0]
    assert f"Read {folder / 'prompt.md'} and do what it says." in output
    assert "Round 1" in start(rounds=1, agent="harness")[0]  # asking again changes nothing
    (start.folder / "plan").write_text("2.0")
    fake = [*FAKE.split(), str(start.folder / "plan")]
    log = subprocess.run(fake, cwd=folder, capture_output=True, text=True, check=True).stdout
    peek = {"type": "tool_use", "name": "Read", "input": {"file_path": "C:\\repo\\held_out.py"}}
    log += json.dumps({"message": {"content": [peek]}})
    (start.folder / "log.jsonl").write_text(log)
    (start.folder / "empty.jsonl").write_text("")
    with pytest.raises(SystemExit, match="no tool calls"):
        improve.used(folder, 1234, start.folder / "empty.jsonl")
    improve.used(folder, 1234, start.folder / "log.jsonl")
    output, found = start(rounds=1, agent="harness")
    assert found["stopped"] == "1 rounds done", output
    used = found["rounds"][0]["used"]
    assert found["rounds"][0]["accepted"]
    assert (used["tokens"], used["reported"]) == (1500, 1234)
    assert used["transcript"]["tokens"] == 1500 and "held_out.py" in used["looked"][0]
    assert len(found["human_steps"]) == 1


def test_a_model_is_judged_by_its_own_speed(start):
    """Reading gets 1.5x faster, then not at all, and the practice programs don't matter."""
    output, found = start(["1.5", "1.5"], rounds=2, model="qwen3.5-0.8b")
    assert [r["accepted"] for r in found["rounds"]] == [True, False], output
    model = found["model"]
    assert model["default_speed"]["read"] == 500 and model["plain_speed"]["read"] == 2000
    assert model["speed"]["read"] == 4000 and found["rounds"][-1]["model_after"]["read"] == 6000
    assert found["rounds"][0]["model_after"]["write"] == model["speed"]["write"]
    report = (start.folder / "work" / "run" / "handoff-02" / "report.md").read_text()
    assert "| 6000" in report and "not compiled" in report and "x 2" in report
    chart = (start.folder / "work" / "run" / "chart.svg").read_text()
    assert "plain tinygrad, its default: 500" in chart


def test_a_change_may_not_only_suit_the_model_it_was_made_for(start):
    """The first change makes reading faster, but writing slower in a model with other sizes."""
    output, found = start(["1.7", "1.5"], rounds=2, model="qwen3.5-0.8b")
    assert [r["accepted"] for r in found["rounds"]] == [False, True], output
    assert f"{models.GUARD}, writing" in found["rounds"][0]["tries"][0]["reason"]
    assert found["rounds"][1]["guard_result"]["ms"]["read"]["before"] > 0


def test_it_says_that_it_waits(tmp_path, monkeypatch, capsys):
    """Once in a while when another job has the lock, and never when it's free."""
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.setattr(improve, "TELL", (0.2, 0.2))
    with improve.gpu():
        pass
    assert "waited" not in capsys.readouterr().err
    other = subprocess.Popen(["flock", str(tmp_path / "gpu.lock"), "sleep", "1.5"])
    time.sleep(0.5)
    with improve.gpu():
        assert other.wait(5) == 0
    assert capsys.readouterr().err.count("Another job has the GPU") >= 2


def test_others_get_a_turn_while_we_judge(tmp_path, monkeypatch):
    """Somebody who waits for the lock gets it at give_way(), and we get it back afterwards."""
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "gpu.lock"))
    wait = f"exec 9>{tmp_path / 'gpu.lock'}; flock 9; echo turn > {tmp_path / 'turn'}"
    with improve.gpu():
        other = subprocess.Popen(["bash", "-c", wait])
        time.sleep(0.5)
        assert not (tmp_path / "turn").exists()
        improve.give_way()
        assert (tmp_path / "turn").exists() and other.wait(5) == 0
        busy = subprocess.run(["flock", "-n", str(tmp_path / "gpu.lock"), "true"])
        assert busy.returncode == 1
    improve.give_way()  # without the lock there's nothing to do


def test_nobody_has_to_wait_for_all_of_a_long_job(tmp_path, monkeypatch):
    """Somebody who waits gets the lock between two holds, and during a long row of jobs."""
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "gpu.lock"))
    wait, turn = (
        f"exec 9>{tmp_path / 'gpu.lock'}; flock 9; touch {tmp_path / 'turn'}",
        tmp_path / "turn",
    )
    with improve.gpu():
        subprocess.Popen(["bash", "-c", wait])
        time.sleep(0.5)
    with improve.gpu():
        assert turn.exists()
    turn.unlink()
    seen = []
    for job in improve.in_turns(range(3), most=0.3):
        if job == 0:
            subprocess.Popen(["bash", "-c", wait])
        time.sleep(0.5)
        seen.append((job, turn.exists()))
    assert seen == [(0, False), (1, True), (2, True)]


def test_a_short_job_passes_the_long_ones_in_line(tmp_path, monkeypatch):
    """Two long jobs wait in line when a short one comes, and it goes first."""
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "gpu.lock"))
    lock, order = tmp_path / "gpu.lock", tmp_path / "order"
    jobs = []
    with improve.gpu():
        for name in ("long 1", "long 2", "short"):
            line = ["flock", f"{lock}.line"] if name != "short" else []
            work = ["bash", "-c", f"echo {name} >> {order}; sleep 0.3"]
            jobs.append(subprocess.Popen([*line, "flock", str(lock), *work]))
            time.sleep(0.3)
        improve.give_way()  # and we join the line at its end
        assert order.read_text().splitlines() == ["short", "long 1", "long 2"]
    assert [job.wait(5) for job in jobs] == [0, 0, 0]


def test_it_waits_while_another_program_uses_the_gpu(monkeypatch, capsys):
    """A short dip isn't enough, and times don't count if it's back before they end."""
    first, times = [60] * 6 + [5, 40, 5, 5, 5], iter(["bad", "good"])
    uses = first + [70, 5, 70, 5, 5, 70, 70, 5] + [5] * 99
    monkeypatch.setattr(improve, "busy", lambda: uses.pop(0))
    monkeypatch.setattr(improve.time, "sleep", lambda _: None)
    monkeypatch.setattr(improve, "last_quiet", 0.0)
    improve.wait_for_quiet(looks=3)
    assert len(uses) == 107 and "60% of the GPU" in capsys.readouterr().out
    monkeypatch.setattr(improve, "wait_for_quiet", lambda: None)
    assert improve.undisturbed(lambda: next(times)) == "good"
    assert "don't count" in capsys.readouterr().out


def test_others_get_the_lock_while_it_waits_for_another_program(monkeypatch, tmp_path):
    """And it has the lock again when that program is done. Work of our own that just ended keeps
    the lock, or it would never get a turn on a busy computer."""
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "lock"))
    monkeypatch.setattr(improve, "last_quiet", 0.0)
    free, uses = [], [60, 60, 5, 5, 5]

    def is_free(_=None):
        with open(tmp_path / "lock", "w") as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

    monkeypatch.setattr(improve, "busy", lambda: uses.pop(0))
    monkeypatch.setattr(improve.time, "sleep", lambda _: free.append(is_free()))
    with improve.gpu():
        improve.wait_for_quiet(looks=3)
        assert free == [False] * 4 and not uses
        monkeypatch.setattr(improve, "last_quiet", 0.0)
        free.clear()
        uses += [60] * 6 + [5, 5, 5]
        improve.wait_for_quiet(looks=3)
        assert free == [False] * 5 + [True] + [False] * 2 and not uses
        assert not is_free()
    assert is_free()
    assert improve.undisturbed(lambda: "times", "NPU") == "times"  # without a look at the GPU


def test_unfinished_work_goes_to_the_next_agent_only(tmp_path):
    for name, code in (("handoff-01", "old"), ("handoff-02", "new")):
        (tmp_path / name / "not-accepted").mkdir(parents=True)
        (tmp_path / name / "not-accepted" / "idea.py").write_text(code)
        (tmp_path / name / "lesson.md").write_text("Try idea.py.")
    about = tmp_path, "CUDA", "causal", "report", "memory", improve.HERE / "passes"
    third = improve.hand_off(*about)
    assert (third / "not-accepted" / "idea.py").read_text() == "new"
    assert "never passed the checks" in (third / "prompt.md").read_text()
    (third / "lesson.md").write_text("Done.")
    (third / "not-accepted" / "idea.py").unlink()
    (third / "not-accepted").rmdir()
    fourth = improve.hand_off(*about)
    assert not (fourth / "not-accepted").exists()
    assert "never passed the checks" not in (fourth / "prompt.md").read_text()


def test_a_new_check_sends_the_passes_we_have_back_for_repair(tmp_path, monkeypatch):
    run = loop.Run(tmp_path / "run", "CUDA", improve.HERE / "passes", tmp_path / "lessons.md")
    kept, checked = [], []
    monkeypatch.setattr(run, "rounds", lambda: [dict(accepted=True)] * len(kept))
    monkeypatch.setattr(run, "newest_passes", lambda: tmp_path)
    monkeypatch.setattr(improve, "gpu", contextlib.nullcontext)
    monkeypatch.setattr(loop, "checks_now", lambda: "old")

    def check_all(chips, *_):
        checked.append(chips)
        return {"CUDA": (9, ["causal: off by 3"]), "CL": (9, [])}

    monkeypatch.setattr(improve, "check_all", check_all)
    start = dict(chips=["CL", "CUDA"], broken={})
    assert run.broken_now(start) == {} and not checked
    monkeypatch.setattr(loop, "checks_now", lambda: "new")
    for _ in range(2):  # until a repair is accepted, and it's checked only once
        assert run.broken_now(start) == {"CUDA": ["causal: off by 3"]} and len(checked) == 1
    kept.append("a repair")
    assert run.broken_now(start) == {} and len(checked) == 1


def test_the_loop_leaves_a_target_that_does_not_get_faster():
    found = {
        name: dict(plain=10, steps=[dict(ms=ms)]) for name, ms in (("linear", 6), ("causal", 5))
    }
    assert loop.choose(found, {"linear": 0, "causal": 0}) == "linear"
    shorter = dict(target="linear", accepted=True, gain=1.0)
    assert loop.in_vain(shorter) and loop.in_vain(dict(accepted=False))
    assert not loop.in_vain(dict(accepted=True, gain=1.2))
    assert loop.choose(found, {"linear": 1, "causal": 0}) == "causal"


def test_the_program_that_changed_most_is_explained():
    times = {"causal": dict(gain=1.0), "linear": dict(gain=0.9), "normal": dict(gain=1.05)}
    assert improve.most_changed(times, "causal") == "linear"
    assert improve.most_changed({"linear": dict(gain=1.0)}, "causal") == "causal"
    assert improve.most_changed({}, "causal") == "causal"


def test_long_lessons_keep_their_start_and_end():
    lesson = "It works. " + "This is why. " * 80 + "Not tried: longer rows."
    short = loop.shorten(lesson)
    assert short.startswith("It works.") and short.endswith("Not tried: longer rows.")
    assert len(short) < 720 and "why. [...] This" in short


def test_the_idea_log_keeps_guesses_apart():
    lesson = "- Reads are shared. My guess is that memory was slow. That is why it helps.\n"
    lesson += "- It is faster on both chips. Not tried: longer rows."
    found = ideas.sort_lesson(lesson)
    assert found["told"] == ["Reads are shared.", "It is faster on both chips."]
    assert found["guess"] == ["My guess is that memory was slow.", "That is why it helps."]
    assert found["open"] == ["Not tried: longer rows."]


def test_a_hand_in_judged_again_leaves_the_other_tries(tmp_path, monkeypatch):
    folder = tmp_path / "run" / "handoff-01"
    (folder / "try-1").mkdir(parents=True)
    (folder / "job.json").write_text(json.dumps(dict(tries=3, hears_back=True)))
    first = dict(number=1, idea="x", time="", accepted=True, kind="accepted", reason="Accepted.")
    (folder / "tries.jsonl").write_text(json.dumps(first) + "\n")
    (folder / "decision.json").write_text("{}")
    slower = dict(accepted=False, kind="slower", reason="Something got slower.")
    monkeypatch.setattr(improve, "judge", lambda *_: dict(slower))
    said = improve.again(folder, "the GPU was busy")
    assert "Something got slower.\nYou can hand in 2 more times." in said
    assert not (folder / "decision.json").exists()
    record = loop.tries(folder)[0]
    assert record["judged_before"]["accepted"] and not record["accepted"]


def test_times_that_a_game_disturbed_do_not_count(monkeypatch):
    """The same code was much faster last time, so the first three timings are thrown away."""
    slow = iter([3.0] * 6 + [1.0] * 99)

    def size(device, name, chunk, passes):
        ms = 100.0 * next(slow) / (2 if passes == "new" else 1)
        code = dict(read=passes, short=passes, write=passes)
        return dict(chunk=16, read=ms, short=ms, write=ms, code=code, compile_seconds=1.0)

    each = lambda device, name, jobs, *_: [size(device, name, *job) for job in jobs]  # noqa: E731
    monkeypatch.setattr(models, "try_sizes", each)
    code = dict(read="old", short="old", write="old")
    last = {16: dict(chunk=16, read=100.0, short=100.0, write=100.0, code=code)}
    monkeypatch.setattr(models, "CHUNKS", [16])
    both = {"before": "old", "after": "new"}
    times = models.compare("CUDA", "tiny", both, {"before": last})[0]
    assert times["read"] == {"before": 100.0, "after": 50.0}


def test_a_model_whose_code_did_not_change_is_not_timed_again(monkeypatch):
    """One start shows that the code is the same. If any part of it isn't, everything is timed."""
    started = []

    def size(device, name, chunk, passes):
        started.append(passes)
        code = dict(read="a", short="a", write="b" if passes == "other" else "a")
        return dict(chunk=chunk, read=90.0, short=90.0, write=90.0, code=code, compile_seconds=1.0)

    each = lambda device, name, jobs, *_: [size(device, name, *job) for job in jobs]  # noqa: E731
    monkeypatch.setattr(models, "try_sizes", each)
    before = {128: size("", "", 128, "old") | dict(read=100.0)}
    started.clear()
    both = {"before": "old", "after": "same", "plain": None}
    times, problem, sizes, _ = models.compare("CUDA", "tiny", both, {"before": before})
    assert started == ["same"] and problem is None and sizes["after"] == before
    assert times["read"] == {"before": 100.0, "after": 100.0}
    started.clear()
    models.compare("CUDA", "tiny", {"before": "old", "after": "other"}, {"before": before})
    assert started.count("other") > 3


def test_close_calls_get_more_starts_and_all_of_them_count(monkeypatch):
    """The first start looks too slow, but it was the odd one out."""
    after = iter([10.4, 9.6, 9.6, 9.7, 9.5])
    seen = lambda *_: ({"causal": dict(plain=20.0, before=10.0, after=next(after))}, None)  # noqa: E731
    monkeypatch.setattr(improve, "time_on", seen)
    times, problem, starts = improve.time_well("CUDA", "new", "old")
    assert problem is None and len(starts) == 5 and times["causal"]["after"] == 9.6
    clear = ({"causal": dict(plain=20.0, before=10.0, after=5.0)}, None)
    monkeypatch.setattr(improve, "time_on", lambda *_: clear)
    assert len(improve.time_well("CUDA", "new", "old")[2]) == 1


def test_the_rest_of_a_prompt_goes_in_smaller_chunks():
    class Model:
        forward = None

    reader, taken = models.Reader(Model, 128), []

    class Out:
        def item(self):
            return 7

    reader.step = lambda jitted, tokens, at: taken.append((at, len(tokens))) or Out()
    assert reader.read(list(range(300))) == 7
    assert taken == [(0, 128), (128, 128), (256, 32), *((at, 1) for at in range(288, 300))]


def test_the_next_agent_gets_the_best_change_that_was_sent_back(start):
    """1.02x is right but too little. It isn't passed on any more once something is accepted."""
    start(["1.01 1.02 broken", "1.5", "1.5"], rounds=3)
    folders = [start.folder / "work" / "run" / f"handoff-0{i}" for i in (1, 2, 3)]
    assert not (folders[0] / "almost").exists() and not (folders[2] / "almost").exists()
    assert "# speed 1.02" in (folders[1] / "almost" / "a.py").read_text()
    said = (folders[1] / "almost.md").read_text()
    assert "Not enough gain" in said and "softmax took longer" in said
    assert "`almost/`" in (folders[1] / "prompt.md").read_text()
    assert "`almost/`" not in (folders[2] / "prompt.md").read_text()


def test_a_new_run_keeps_what_earlier_runs_learned(start):
    (start.folder / "lessons.md").write_text(f"# What we know\n{loop.LESSONS}- Old wisdom.\n")
    start(["1.5", "1.6"], rounds=2)
    text = (start.folder / "lessons.md").read_text()
    assert "Old wisdom" in text and text.count(loop.LESSONS) == 1
    assert text.count("Round 1") == 1 and "Round 2" in text


def test_a_workspace_has_no_held_out_programs(tmp_path):
    loop.workspace(tmp_path / "copy")
    names = [p.name for p in (tmp_path / "copy").rglob("*")]
    assert "build.py" in names and "one_kernel.py" in names and "model.py" in names
    assert not [n for n in names if "held" in n or n.endswith(".uir")]


def test_a_round_can_be_left_out_of_the_stopping_rule(tmp_path):
    run = loop.Run(tmp_path / "run", "CUDA", tmp_path, tmp_path / "lessons.md")
    for i, accepted in enumerate((True, False, False), 1):
        folder = run.folder / f"handoff-{i:02}"
        folder.mkdir()
        used = dict(tokens=10, known=True)
        (folder / "round.json").write_text(json.dumps(dict(accepted=accepted, used=used)))
    improve.human(run.folder, "started the run")
    assert "in a row" in run.should_stop(4, 0, True)
    improve.human(run.folder, "fixed the loop", skip=2)
    assert run.should_stop(4, 0, True) is None
    assert run.should_stop(3, 0, True) == "3 rounds done"  # it still counts as a round
