"""The search for good numbers. No GPU needed."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tune  # noqa: E402

PASS = 'CHIPS = ["CUDA"]\nBUSY = 256  # teams\nROWS = 4\n'


@pytest.fixture
def passes(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "cache" / "lock"))
    (tmp_path / "passes").mkdir()
    (tmp_path / "passes" / "a.py").write_text(PASS)
    return tmp_path / "passes"


def number(folder, name):
    return float(tune.value_of((folder / "a.py").read_text(), name))


def test_only_the_number_changes():
    text = tune.with_value(PASS, "BUSY", "64")
    assert text == PASS.replace("256", "64") and tune.value_of(text, "BUSY") == "64"
    with pytest.raises(SystemExit, match="no line"):
        tune.with_value(PASS, "TEAMS", "1")


def test_it_finds_the_best_numbers_one_at_a_time(passes):
    def score(new, old):
        assert number(old, "BUSY") == 256  # always next to where it started
        gain = {64: 1.1, 128: 1.2, 256: 1.0}[number(new, "BUSY")] * number(new, "ROWS") / 4
        return gain, gain, {}

    options = {"BUSY": ["64", "128", "256"], "ROWS": ["2", "8"]}
    best, tried = tune.tune(passes, "a", options, score)
    assert (tune.value_of(best, "BUSY"), tune.value_of(best, "ROWS")) == ("128", "8")
    assert len(tried) == 4  # the present value isn't timed against itself
    assert (passes / "a.py").read_text() == PASS


def test_noise_slower_programs_and_crashes_change_nothing(passes):
    for average, slowest in ((1.005, 1.0), (1.5, 0.9), (0, 0)):
        best, _ = tune.tune(
            passes, "a", {"BUSY": ["64"]}, lambda *_, x=(average, slowest): (*x, {})
        )
        assert best == PASS
