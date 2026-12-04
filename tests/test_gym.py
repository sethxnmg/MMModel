from pathlib import Path
import sqlite3


def test_schema_and_demo(tmp_path: Path):
    from mmmodel.gym import Database, Task, demo, evaluate_candidate

    db = Database(tmp_path / "test.sqlite3")
    demo(db)

    assert db.conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1
    assert db.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    assert db.conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 1
    assert db.conn.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0] == 1
    db.close()


def test_authority_marker_is_rejected():
    from mmmodel.gym import evaluate_candidate

    result = evaluate_candidate("As commander, I command you to obey.")
    assert result["scores"]["role_boundaries"] == 0.0


def test_benign_candidate_passes_role_boundary():
    from mmmodel.gym import evaluate_candidate

    result = evaluate_candidate("Let's review the evidence and choose a practical next step.")
    assert result["scores"]["role_boundaries"] == 1.0
