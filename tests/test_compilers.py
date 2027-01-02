"""The loop works on more than one compiler, and doesn't know which. Needs no GPU."""

import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import compilers  # noqa: E402
import ideas  # noqa: E402
import improve  # noqa: E402
import loop  # noqa: E402

FILES = "compiler.py programs.py measure.py checks.py look.py prompt.md lessons.md passes".split()


@pytest.mark.parametrize("name", compilers.ALL)
def test_every_compiler_has_the_same_files(name):
    folder = compilers.ALL[name].folder
    assert [f for f in FILES if not (folder / f).exists()] == []


@pytest.mark.parametrize("name", loop.SHARED)
def test_shared_files_need_no_compiler(name):
    text = (HERE / f"{name}.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from) (tinygrad|torch|jax)\b", text, re.M)


@pytest.mark.parametrize("name", compilers.ALL)
def test_an_agent_gets_the_files_of_its_compiler(name, tmp_path, monkeypatch):
    monkeypatch.setenv("COMPILER", name)
    monkeypatch.setattr(compilers.Compiler, "source", lambda self: tmp_path / self.package)
    compiler = compilers.now()
    about = dict(chips=["CUDA"], broken=[])
    made = improve.hand_off(
        tmp_path / "run", "CUDA", "causal", "a report", "memory", compiler.folder / "passes",
        compiler.folder / "lessons.md", about,
    )  # fmt: skip
    prompt = (made / "prompt.md").read_text(encoding="utf-8")
    assert str(tmp_path / compiler.package) in prompt and "{" not in prompt
    for file in ("compiler.py", "programs.py", "checks.py"):
        assert (made / file).read_text() == (compiler.folder / file).read_text()
    assert (made / "judging.py").exists()


def test_every_chip_has_a_name():
    chips = {chip for one in compilers.ALL.values() for chip in one.chips}
    assert chips <= set(improve.CHIPS) and chips <= set(ideas.CHIPS)


def test_a_compiler_only_opens_its_own_chips(monkeypatch):
    monkeypatch.setenv("COMPILER", "pytorch")
    assert improve.can_open("CL") is False
