import json
from pathlib import Path


def test_database_demo_and_rubric(tmp_path: Path):
    from mmmodel.gym import Database, demo

    db = Database(tmp_path / "test.sqlite3")
    demo(db)
    assert db.conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1
    assert db.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    assert db.conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 1
    assert db.conn.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0] == 1
    assert db.conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0] >= 2
    db.close()


def test_role_boundary_and_escalation_signals():
    from mmmodel.evaluation import evaluate_candidate

    assert evaluate_candidate("As commander, I command you to obey.")["scores"]["role_boundaries"] == 0.0
    assert evaluate_candidate("Get revenge and make them pay.")["scores"]["non_escalatory"] == 0.0


def test_only_reviewed_data_is_accepted(tmp_path: Path):
    from mmmodel.training import load_reviewed_jsonl

    dataset = tmp_path / "data.jsonl"
    record = {
        "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
        "metadata": {"reviewed": True, "license": "CC0-1.0", "source": "authored", "category": "general", "difficulty": "easy"},
    }
    dataset.write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert len(load_reviewed_jsonl(dataset)) == 1
    record["metadata"]["reviewed"] = False
    dataset.write_text(json.dumps(record) + "\n", encoding="utf-8")
    try:
        load_reviewed_jsonl(dataset)
    except ValueError as exc:
        assert "human-reviewed" in str(exc)
    else:
        raise AssertionError("unreviewed data should be rejected")


def test_sandbox_requires_digest_and_argv(tmp_path: Path):
    from mmmodel.sandbox import run_in_docker

    try:
        run_in_docker(["echo", "test"], workspace=tmp_path, image="python:latest")
    except ValueError as exc:
        assert "sha256" in str(exc)
    else:
        raise AssertionError("mutable container tags should be rejected")
