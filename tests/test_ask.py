"""Asking whether an idea is always right."""

import json

import pytest

import ask

GOOD = """idea: skip hidden scores
if proved: hand it in
if broken: narrow it
if not settled: test more

```python
def before(x): return x
```
"""


@pytest.fixture
def folders(tmp_path, monkeypatch):
    work, home = tmp_path / "run" / "handoff-01", tmp_path / "home"
    (work / "passes").mkdir(parents=True)
    (work / "passes" / "a.py").write_text("1")
    monkeypatch.setenv("ASK_FOLDER", str(home))
    return work, home


def reply(home, number, verdict, text="text"):
    folder = home / f"run-handoff-01-{number}"
    (folder / "answer.md").write_text(text)
    (folder / "answer.json").write_text(json.dumps(dict(verdict=verdict)))


def test_a_question_goes_out_and_its_answer_comes_back(folders):
    work, home = folders
    (work / "question.md").write_text(GOOD)
    assert "was sent" in ask.ask(work)
    assert (home / "run-handoff-01-1" / "question.md").read_text() == GOOD
    (work / "passes" / "a.py").write_text("2")
    assert (work / "questions/1/passes/a.py").read_text() == "1"  # as it was when it asked
    assert "Not yet" in ask.answer(work, wait=0)
    assert "no answer yet" in ask.ask(work)
    reply(home, 1, "broken", "BROKEN for x = 0")
    assert ask.answer(work, wait=0) == "BROKEN for x = 0"
    seen = [json.loads(x) for x in (work / "questions/1/answers.jsonl").read_text().splitlines()]
    assert [x["verdict"] for x in seen] == [None, "broken"]
    assert json.loads((work / "questions/1/asked.json").read_text())["plan"]["idea"]


def test_three_questions_and_unreadable_ones_are_free(folders):
    work, home = folders
    (work / "question.md").write_text(GOOD)
    for number, verdict in enumerate(["proved", "error", "broken", "not settled"], 1):
        assert "was sent" in ask.ask(work)
        reply(home, number, verdict)
    assert "No more questions" in ask.ask(work)


def test_a_corrected_answer_still_reaches_the_agent(folders):
    work, home = folders
    (work / "question.md").write_text(GOOD)
    ask.ask(work)
    reply(home, 1, "error", "no square")
    assert "no square" in ask.answer(work, wait=0)
    ask.ask(work)
    assert "Question 1" not in ask.answer(work, wait=0)  # nothing new there
    reply(home, 1, "broken", "BROKEN after all")
    saw = ask.answer(work, wait=0)
    assert "Not yet" in saw and "BROKEN after all" in saw
    assert "BROKEN" not in ask.answer(work, wait=0)  # shown only once
    assert len((work / "questions/1/answers.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("line", ["idea", "if proved", "if broken", "if not settled"])
def test_a_question_without_a_plan_is_not_sent(folders, line):
    work, home = folders
    (work / "question.md").write_text(GOOD.replace(f"{line}:", "x:"))
    assert f"`{line}:`" in ask.ask(work) and not home.exists()
    (work / "question.md").write_text(GOOD.replace(f"{line}:", f"{line}: {'x' * 201}"))
    assert "at most 200" in ask.ask(work) and not home.exists()


def test_it_is_off_without_a_folder(folders, monkeypatch):
    assert "question.md" in ask.about("improve.py", "folder")
    monkeypatch.delenv("ASK_FOLDER")
    assert ask.about("improve.py", "folder") == ""
    assert "off" in ask.ask(folders[0])
