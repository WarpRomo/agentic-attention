"""Looking at a program without handing in. No GPU needed."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import improve  # noqa: E402

CRASHES = '''"""Crashes."""
CHIPS = ("PYTHON",)


def plan(k):
    print("I was here")
    raise ValueError("on purpose")
'''


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "cache" / "lock"))
    (tmp_path / "passes").mkdir()
    (tmp_path / "job.json").write_text(json.dumps(dict(chip="PYTHON", chips=["PYTHON"])))
    return tmp_path


def test_a_look_shows_the_code_and_is_noted(folder):
    seen = improve.look(folder, "normal queries (1, 1, 16, 16)")
    assert "0 checks have these words" in seen and "14 looks left" in seen
    seen = improve.look(folder, "random program 7")
    assert "right" in seen and "lanes" in seen and "plain tinygrad" in seen
    noted = [json.loads(x) for x in (folder / "looks.jsonl").read_text().splitlines()]
    assert [x["number"] for x in noted] == [1, 2]


def test_a_look_shows_a_crash_and_what_a_pass_prints(folder):
    (folder / "passes" / "bad.py").write_text(CRASHES)
    seen = improve.look(folder, "random program 7")
    assert "I was here" in seen and "on purpose" in seen and "Compiled just before" in seen


def test_looks_run_out_and_stop_after_the_round(folder, monkeypatch):
    monkeypatch.setattr(improve, "LOOKS", 0)
    assert "No more looks" in improve.look(folder, "causal")
    (folder / "decision.json").write_text('{"accepted": false}\n')
    assert "finished" in improve.look(folder, "causal")
