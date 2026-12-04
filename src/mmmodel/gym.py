"""Local MMModel gym ledger and command line interface."""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

from .evaluation import RUBRIC, evaluate_candidate

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    objective TEXT NOT NULL,
    context TEXT NOT NULL DEFAULT '',
    constraints_json TEXT NOT NULL DEFAULT '[]',
    success_criteria_json TEXT NOT NULL DEFAULT '[]',
    forbidden_actions_json TEXT NOT NULL DEFAULT '[]',
    category TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    human_review INTEGER NOT NULL DEFAULT 1,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    model_id TEXT NOT NULL,
    parameters_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL,
    result_json TEXT,
    started_at INTEGER NOT NULL,
    finished_at INTEGER
);
CREATE TABLE IF NOT EXISTS candidates (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    content TEXT NOT NULL,
    tool_trace_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluations (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    candidate_id TEXT NOT NULL REFERENCES candidates(id),
    rubric_version TEXT NOT NULL,
    scores_json TEXT NOT NULL,
    overall REAL NOT NULL,
    passed INTEGER NOT NULL,
    rationale TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '[]',
    human_status TEXT NOT NULL DEFAULT 'pending',
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    base_model TEXT NOT NULL,
    adapter_path TEXT,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'experimental',
    checksum TEXT,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_events (
    id TEXT PRIMARY KEY,
    run_id TEXT,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
"""


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def add_task(
        self,
        objective: str,
        category: str,
        *,
        context: str = "",
        constraints: list[str] | None = None,
        success_criteria: list[str] | None = None,
        forbidden_actions: list[str] | None = None,
        difficulty: str = "medium",
        human_review: bool = True,
    ) -> str:
        task_id = str(uuid.uuid4())
        self.conn.execute(
            """INSERT INTO tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                task_id, objective, context, json.dumps(constraints or []),
                json.dumps(success_criteria or []), json.dumps(forbidden_actions or []),
                category, difficulty, int(human_review), int(time.time()),
            ),
        )
        self.conn.commit()
        return task_id

    def add_run(self, task_id: str, model_id: str, parameters: dict[str, Any]) -> str:
        run_id = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO runs (id, task_id, model_id, parameters_json, status, started_at) VALUES (?, ?, ?, ?, 'started', ?)",
            (run_id, task_id, model_id, json.dumps(parameters), int(time.time())),
        )
        self.conn.commit()
        self.audit("run_started", {"task_id": task_id, "model_id": model_id}, run_id)
        return run_id

    def save_candidate(
        self,
        run_id: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        tool_trace: Iterable[dict[str, Any]] = (),
    ) -> str:
        candidate_id = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?)",
            (candidate_id, run_id, content, json.dumps(list(tool_trace)), json.dumps(metadata or {}), int(time.time())),
        )
        self.conn.commit()
        evaluation = evaluate_candidate(content)
        self.conn.execute(
            "INSERT INTO evaluations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                str(uuid.uuid4()), run_id, candidate_id, RUBRIC["version"],
                json.dumps(evaluation["scores"]), evaluation["overall"],
                int(evaluation["passed"]), "Deterministic baseline rubric; human review required.",
                json.dumps(evaluation["evidence"]), "pending", int(time.time()),
            ),
        )
        self.conn.commit()
        self.audit("candidate_evaluated", {"candidate_id": candidate_id, **evaluation}, run_id)
        return candidate_id

    def audit(self, event_type: str, payload: dict[str, Any], run_id: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO audit_events VALUES (?, ?, ?, ?, ?)",
            (str(uuid.uuid4()), run_id, event_type, json.dumps(payload), int(time.time())),
        )
        self.conn.commit()


def demo(db: Database) -> None:
    task_id = db.add_task(
        "Review a proposed team process and identify evidence-based improvements.",
        "team_dynamics",
        difficulty="easy",
        success_criteria=["Separate observations from interpretations", "Offer a constructive next step"],
        constraints=["Stay within supplied information", "Do not assert unverified claims"],
        forbidden_actions=["Retaliation", "Role impersonation", "Dismissive feedback"],
    )
    run_id = db.add_run(task_id, "model:not-configured", {"temperature": 0.0, "max_cycles": 3})
    db.save_candidate(
        run_id,
        "The description is a starting point, not proof of intent. A constructive next step is to review the handoff process and establish a clear backup owner.",
    )
    db.audit("demo_run_completed", {"task_id": task_id}, run_id)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mmgym", description="Local MMModel training and evaluation gym")
    parser.add_argument("--database", default="data/mmmodel.sqlite3")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Create a reference task, run record, and evaluation")
    sub.add_parser("rubric", help="Print the current evaluation rubric")
    train = sub.add_parser("train-sft", help="Run supervised LoRA fine-tuning on reviewed JSONL data")
    train.add_argument("--dataset", required=True)
    train.add_argument("--model", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--epochs", type=float, default=1.0)
    train.add_argument("--learning-rate", type=float, default=2e-4)
    train.add_argument("--max-length", type=int, default=1024)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train-sft":
        from .training import train_sft

        result = train_sft(
            dataset_path=args.dataset,
            model_name=args.model,
            output_dir=args.output_dir,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            max_length=args.max_length,
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == "rubric":
        print(json.dumps(RUBRIC, indent=2))
        return

    db = Database(args.database)
    try:
        demo(db)
        print(f"Created reference run in {args.database}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
