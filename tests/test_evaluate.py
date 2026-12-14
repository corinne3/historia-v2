import json

from historia import evaluate
from historia.llm import ModelSet
from tests.fakes import FakeModel

ROLES = {r: ["fake:a"] for r in ("planner", "writer", "adapter", "reviewer")}


def test_eval_run_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    cases = evaluate.load_cases()
    assert len(cases) >= 20
    fake = FakeModel([2, 5] + [5] * 10)
    models = ModelSet("fake", ROLES, {"fake:a": fake.runnable()})
    for case in [cases[0], next(c for c in cases if c["story"] == "nina")]:
        record = evaluate.run_case(case, models, max_iterations=3)
        assert record["ok"], record.get("error")
        (tmp_path / "fake").mkdir(exist_ok=True)
        (tmp_path / "fake" / f"{case['id']}.json").write_text(json.dumps(record), encoding="utf-8")
    first = json.loads((tmp_path / "fake" / f"{cases[0]['id']}.json").read_text())
    assert first["iterations"] == 2 and first["passed"] and not first["passed_first"]
    table = evaluate.report()
    assert "| fake | 2 | 0 % | 50 % | 100 % |" in table


def test_crash_is_recorded(tmp_path):
    broken = FakeModel([], fail_first=1000)
    models = ModelSet("fake", ROLES, {"fake:a": broken.runnable()})
    record = evaluate.run_case(evaluate.load_cases()[0], models, max_iterations=3)
    assert not record["ok"]
    assert record["format_errors"]["fake:a"] == 2  # one try + one retry


def test_same_judge_rescores_every_chapter(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    fake = FakeModel([5] * 10)
    models = ModelSet("fake", ROLES, {"fake:a": fake.runnable()})
    case = evaluate.load_cases()[0]
    (tmp_path / "fake").mkdir()
    (tmp_path / "fake" / "x.json").write_text(json.dumps(evaluate.run_case(case, models, 3)), encoding="utf-8")
    judge = FakeModel([3])
    monkeypatch.setattr(ModelSet, "chat", lambda self, model_id: judge.runnable())
    evaluate.judge("fake:judge")
    record = json.loads((tmp_path / "fake" / "x.json").read_text())
    assert record["judges"]["fake_judge"]["score"] == 3.0
    assert "fake_judge: 3.00" in evaluate.report()
