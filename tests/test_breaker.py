"""The agent that looks for wrong answers: what counts as a find. Runs without a GPU."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import breaker  # noqa: E402

CASE = """
from tinygrad import Tensor
def make(draw):
    return [{made}]
def program(x):
    return x + 1{more}
"""


def outcome(tmp_path, monkeypatch, made="Tensor([1.0, 2.0]).realize()", more=""):
    monkeypatch.setenv("DEV", "PYTHON")
    (tmp_path / "job.json").write_text('{"chip": "PYTHON"}')
    (tmp_path / "passes").mkdir(exist_ok=True)
    (tmp_path / "case.py").write_text(CASE.format(made=made, more=more))
    return breaker.outcome(tmp_path, [0, 1])


def test_mistakes_of_the_case_itself_dont_count(tmp_path, monkeypatch):
    typo = outcome(tmp_path, monkeypatch, made="Tensr(1)")
    assert "Tensr" in typo["error"] and not breaker.decide([typo, typo])[0]
    plain = outcome(tmp_path, monkeypatch, more=" + missing")
    assert "missing" in plain["plain"] and not breaker.decide([plain, plain])[0]
    right = outcome(tmp_path, monkeypatch)
    assert right == dict(problems=[None, None])
    assert breaker.decide([right, right]) == (False, "The passes were right for all 4 draws.")


def test_only_what_is_wrong_every_time_counts():
    always, once = dict(problems=["NaN", "NaN"]), dict(problems=["NaN", None])
    assert breaker.decide([always, always])[0]
    counts, text = breaker.decide([always, once])
    assert not counts and "only 3 of 4" in text


def test_a_wrong_small_row_cant_hide_behind_a_large_one():
    import checks

    exact = np.array([[1e6, 2e6], [1.0, 2.0]], "f4")
    ours = exact + np.array([[0, 0], [0.5, 0]], "f4")
    assert checks.wrong(ours.ravel(), exact.ravel(), exact.ravel()) is None
    assert "1 of 2 rows" in checks.wrong_row(ours.ravel(), exact.ravel(), exact.ravel(), 2)
    assert checks.wrong_row(exact.ravel(), exact.ravel(), exact.ravel(), 2) is None


def test_tries_run_out_and_finds_become_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "lock"))
    monkeypatch.setattr(breaker, "TRIES", 2)
    monkeypatch.setattr(breaker, "outcome", lambda *_: dict(problems=["NaN"]))
    folder = tmp_path / "one"
    folder.mkdir()
    assert "First write" in breaker.attempt(folder)
    (folder / "case.py").write_text("x = 1\n")
    (folder / "why.txt").write_text("it is wrong\n")
    assert "This counts" in breaker.attempt(folder) and "0 tries left" in breaker.attempt(folder)
    assert "No tries left" in breaker.attempt(folder)
    assert "one-1, one-2" in breaker.keep(folder, tmp_path / "breaks")
    assert (tmp_path / "breaks" / "one-1.py").read_text() == "# it is wrong\nx = 1\n"
    assert json.loads((folder / "tries.jsonl").read_text().splitlines()[0])["why"] == "it is wrong"
