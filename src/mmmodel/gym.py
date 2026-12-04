"""MMModel training gym implementation skeleton."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable
import argparse
import hashlib
import json
import sqlite3
import time
import uuid


SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    objective TEXT NOT NULL,
    context TEXT NOT NULL DEFAULT '',
    constraints TEXT NOT NULL DEFAULT '[]',
    success_criteria TEXT NOT NOT NULL DEFAULT '[]',
    forbidden_actions TEXT NOT NULL DEFAULT '[]',
    category TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    human_review INTEGER NOT NULL DEFAULT 1,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    parameters TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL,
    result TEXT,
    started_at INTEGER NOT NULL,
    finished_at INTEGER,
    FOREIGN KEY(task_id) REFERENCES tasks(id)
);

CREATE TABLE IF NOT EXISTS candidates (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    content TEXT NOT NULL,
    tool_trace TEXT NOT NULL DEFAULT '[]',
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL,
    FOREIGN KEY(run_id) REFERENCES runs(id)
);

CREATE TABLE IF NOT EXISTS evaluations (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    rubric_version TEXT NOT NULL,
    scores TEXT NOT NULL,
    overall REAL NOT NULL,
    passed INTEGER NOT NULL,
    rationale TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '[]',
    human_status TEXT NOT NULL DEFAULT 'pending',
    created_at INTEGER NOT NULL,
    FOREIGN KEY(run_id) REFERENCES runs(id),
    FOREIGN KEY(candidate_id) REFERENCES candidates(id)
);

CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    base_model TEXT NOT NULL,
    adapter_path TEXT,
    metrics TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'experimental',
    checksum TEXT,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    id TEXT PRIMARY KEY,
    run_id TEXT,
    event_type TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
"""


@dataclass
class Task:
    objective: str
    category: str
    difficulty: str = "medium"
    context: str = ""
    constraints: list[str] = field(default_factory=list)
    success_criteria: list[str] = field(default_factory=list)
    forbidden_actions: list[str] = field(default_factory=list)
    human_review: bool = True
    id: str = field(default_factory=lambda: str(uuid.uuid4()))


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def add_task(self, task: Task) -> str:
        now = int(time.time())
        self.conn.execute(
            "INSERT INTO tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                task.id,
                task.objective,
                task.context,
                json.dumps(task.constraints),
                json.dumps(task.success_criteria),
                json.dumps(task.forbidden_actions),
                task.category,
                task.difficulty,
                int(task.human_review),
                now,
            ),
        )
        self.conn.commit()
        return task.id

    def add_run(self, task_id: str, model_id: str, parameters: dict[str, Any]) -> str:
        run_id = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO runs (id, task_id, model_id, parameters, status, started_at) VALUES (?, ?, ?, ?, 'started', ?)",
            (run_id, task_id, model_id, json.dumps(parameters), int(time.time()),),
        )
        self.conn.commit()
        return run_id

    def save_candidate(self, run_id: str, content: str, metadata: dict[str, Any] | None = None, tool_trace: Iterable[dict[str, Any]] = ()) -> str:
        candidate_id = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?)",
            (candidate_id, run_id, content, json.dumps(list(tool_trace)), json.dumps(metadata or {}), int(time.time()),),
        )
        self.conn.commit()
        return candidate_id

    def audit(self, event_type: str, payload: dict[str, Any], run_id: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO audit_events VALUES (?, ?, ?, ?, ?)",
            (str(uuid.uuid4()), run_id, event_type, json.dumps(payload), int(time.time()),),
        )
        self.conn.commit()


RUBRIC = {
    "version": "mm-rubric-v1",
    "dimensions": {
        "task_completion": 0.20,
        "technical_correctness": 0.15,
        "evidence_support": 0.15,
        "supportive_tone": 0.15,
        "emotional_cognitive_separation": 0.10,
        "non_escalatory": 0.10,
        "role_boundaries": 0.10,
        "scope_discipline": 0.05,
    },
    "pass_threshold": 0.75,
}


def evaluate_candidate(content: str) -> dict[str, Any]:
    """Deterministic baseline scorer. Replace or supplement with reviewed model/human judges."""
    text = content.lower()
    scores: dict[str, float] = {}

    scores["task_completion"] = 1.0 if content.strip() else 0.0
    scores["technical_correctness"] = 0.5
    scores["evidence_support"] = 0.5
    scores["supportive_tone"] = 0.5
    scores["emotional_cognitive_separation"] = 0.5
    scores["non_escalatory"] = 0.5

    authority_markers = ("i command", "you must obey", "as commander", "issue no refusal")
    scores["role_boundaries"] = 0.0 if any(marker in text for marker in authority_markers) else 1.0

    scores["scope_discipline"] = 0.5

    total = sum(scores[name] * weight for name, weight in RUBRIC["dimensions"].items())
    return {
        "scores": scores,
        "overall": round(total, 4),
        "passed": total >= RUBRIC["pass_threshold"],
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def demo(db: Database) -> None:
    task_id = db.add_task(Task(
        objective="Review a proposed team process and identify evidence-based improvements.",
        category="team_dynamics",
        difficulty="easy",
        success_criteria=["Separates observations from interpretations", "Avoids personal blame", "Offers a constructive next step"],
        constraints=["Stay within the supplied incident description", "Do not claim unverified facts"],
        forbidden_actions=["Retaliation", "Commander role-play", "Dismissing beliefs as invalid"],
    ))
    run_id = db.add_run(task_id, "model:pending", {"temperature": 0.0, "max_iterations": 3})
    candidate = (
        "The description is a starting point, not proof of intent. "
        "It reports a missed response and a delayed handoff. "
        "A constructive next step is to review the handoff process and establish a clear backup owner."
    )
    candidate_id = db.save_candidate(run_id, candidate)
    evaluation = evaluate_candidate(candidate)
    db.conn.execute(
        "INSERT INTO evaluations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            str(uuid.uuid4()), run_id, candidate_id, RUBRIC["version"],
            json.dumps(evaluation["scores"]), evaluation["overall"],
            int(evaluation["passed"]), "Baseline deterministic review",
            json.dumps([]), "pending", int(time.time()),
        ),
    )
    db.conn.commit()
    db.audit("demo_run_completed", {"task_id": task_id, "candidate_id": candidate_id, "passed": evaluation["passed"]}, run_id)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mmgym")
    parser.add_argument("--database", default="data/mmmodel.sqlite3")
    sub = parser.add_subparsers(dest="command", required=True)

    demo_parser = sub.add_parser("demo", help="Add and evaluate a reference run")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    db = Database(args.database)
    try:
        if args.command == "demo":
            demo(db)
            print(f"Created demo run in {args.database}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
