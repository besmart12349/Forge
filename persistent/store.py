from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_utc(value: datetime | None = None) -> str:
    current = value or utc_now()
    return current.astimezone(timezone.utc).isoformat(timespec="seconds")


# Lifetime model-call ceiling per task. Explicit-duration tasks are otherwise bounded
# only by wall-clock time, which can be seven days of provider spend.
TASK_MODEL_CALL_CEILING = 500


class PersistentStore:
    """Private SQLite store for explicit memories, reminders, and execution events."""

    def __init__(self, home: Path):
        self.home = Path(home).expanduser()
        self.home.mkdir(parents=True, exist_ok=True)
        try:
            self.home.chmod(0o700)
        except OSError:
            pass
        self.database = self.home / "persistent.sqlite3"
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _db(self):
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'user'
                );
                CREATE TABLE IF NOT EXISTS automations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    due_at_utc TEXT NOT NULL,
                    timezone TEXT NOT NULL,
                    message TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    fired_at TEXT,
                    processing_started_at TEXT,
                    next_attempt_at TEXT,
                    last_error TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_automations_due
                    ON automations(status, due_at_utc);
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    perseverance_mode TEXT NOT NULL DEFAULT 'balanced',
                    checkpoint_json TEXT NOT NULL DEFAULT '{}',
                    result TEXT,
                    last_error TEXT,
                    revision INTEGER NOT NULL DEFAULT 1,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    lease_token TEXT,
                    lease_until TEXT,
                    pause_reason TEXT,
                    requested_duration_seconds INTEGER,
                    deadline_at TEXT,
                    continue_until_deadline INTEGER NOT NULL DEFAULT 0,
                    system_prompt TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL DEFAULT '',
                    auto_start INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_tasks_status_updated
                    ON tasks(status, updated_at DESC);
                CREATE TABLE IF NOT EXISTS task_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    event_type TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_task_events_task_seq
                    ON task_events(task_id, seq);
                CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS dream_runs (
                    id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    source_revision INTEGER NOT NULL,
                    input_hash TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('running','completed','failed')),
                    output_json TEXT,
                    error TEXT,
                    attempts INTEGER NOT NULL DEFAULT 1,
                    lease_until TEXT NOT NULL,
                    lease_token TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(task_id, source_revision)
                );
                CREATE INDEX IF NOT EXISTS idx_dream_runs_task
                    ON dream_runs(task_id, source_revision DESC);

            """)
            automation_columns = {row["name"] for row in db.execute("PRAGMA table_info(automations)").fetchall()}
            if "processing_started_at" not in automation_columns:
                db.execute("ALTER TABLE automations ADD COLUMN processing_started_at TEXT")
            if "next_attempt_at" not in automation_columns:
                db.execute("ALTER TABLE automations ADD COLUMN next_attempt_at TEXT")
            if "last_error" not in automation_columns:
                db.execute("ALTER TABLE automations ADD COLUMN last_error TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS idx_automations_retry ON automations(status, next_attempt_at)")
            task_columns = {row["name"] for row in db.execute("PRAGMA table_info(tasks)").fetchall()}
            if "lease_token" not in task_columns:
                db.execute("ALTER TABLE tasks ADD COLUMN lease_token TEXT")
            if "lease_until" not in task_columns:
                db.execute("ALTER TABLE tasks ADD COLUMN lease_until TEXT")
            if "pause_reason" not in task_columns:
                db.execute("ALTER TABLE tasks ADD COLUMN pause_reason TEXT")
            if "requested_duration_seconds" not in task_columns:
                db.execute("ALTER TABLE tasks ADD COLUMN requested_duration_seconds INTEGER")
            if "deadline_at" not in task_columns:
                db.execute("ALTER TABLE tasks ADD COLUMN deadline_at TEXT")
            if "continue_until_deadline" not in task_columns:
                db.execute("ALTER TABLE tasks ADD COLUMN continue_until_deadline INTEGER NOT NULL DEFAULT 0")
            if "system_prompt" not in task_columns:
                db.execute("ALTER TABLE tasks ADD COLUMN system_prompt TEXT NOT NULL DEFAULT ''")
            if "model" not in task_columns:
                db.execute("ALTER TABLE tasks ADD COLUMN model TEXT NOT NULL DEFAULT ''")
            if "auto_start" not in task_columns:
                db.execute("ALTER TABLE tasks ADD COLUMN auto_start INTEGER NOT NULL DEFAULT 0")
            if "model_calls" not in task_columns:
                db.execute("ALTER TABLE tasks ADD COLUMN model_calls INTEGER NOT NULL DEFAULT 0")
            dream_columns = {row["name"] for row in db.execute("PRAGMA table_info(dream_runs)").fetchall()}
            if "lease_token" not in dream_columns:
                db.execute("ALTER TABLE dream_runs ADD COLUMN lease_token TEXT NOT NULL DEFAULT ''")
        try:
            self.database.chmod(0o600)
        except OSError:
            pass

    def add_memory(self, content: str, tags: list[str] | None = None, source: str = "user") -> dict:
        content = content.strip() if isinstance(content, str) else ""
        if not content or len(content) > 4000:
            raise ValueError("Memory must contain 1–4000 characters.")
        clean_tags = [str(tag).strip()[:40] for tag in (tags or [])[:12] if str(tag).strip()]
        row = {
            "id": uuid.uuid4().hex,
            "content": content,
            "tags": clean_tags,
            "created_at": iso_utc(),
            "source": source[:40],
        }
        with self._db() as db:
            db.execute(
                "INSERT INTO memories(id, content, tags, created_at, source) VALUES(?,?,?,?,?)",
                (row["id"], row["content"], json.dumps(clean_tags), row["created_at"], row["source"]),
            )
        return row

    @staticmethod
    def _tokens(value: str) -> set[str]:
        return {token for token in re.findall(r"[a-z0-9']{2,}", value.lower()) if token}

    def search_memories(self, query: str, limit: int = 5) -> list[dict]:
        query_tokens = self._tokens(query)
        if not query_tokens:
            return []
        with self._db() as db:
            rows = db.execute("SELECT * FROM memories ORDER BY created_at DESC LIMIT 500").fetchall()
        ranked = []
        for row in rows:
            tokens = self._tokens(row["content"] + " " + row["tags"])
            overlap = len(query_tokens & tokens)
            if overlap:
                ranked.append((overlap / max(1, len(query_tokens)), row))
        ranked.sort(key=lambda item: (item[0], item[1]["created_at"]), reverse=True)
        return [{
            "id": row["id"], "content": row["content"],
            "tags": json.loads(row["tags"]), "created_at": row["created_at"],
            "source": row["source"],
        } for _, row in ranked[:max(1, min(limit, 10))]]

    def list_memories(self, limit: int = 100) -> list[dict]:
        with self._db() as db:
            rows = db.execute(
                "SELECT * FROM memories ORDER BY created_at DESC LIMIT ?",
                (max(1, min(limit, 500)),),
            ).fetchall()
        return [{
            "id": row["id"], "content": row["content"], "tags": json.loads(row["tags"]),
            "created_at": row["created_at"], "source": row["source"],
        } for row in rows]

    def delete_memory(self, memory_id: str) -> bool:
        with self._db() as db:
            cursor = db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        return cursor.rowcount > 0

    def create_reminder(self, due_at: datetime, message: str, timezone_name: str) -> dict:
        message = message.strip() if isinstance(message, str) else ""
        if not message or len(message) > 1000:
            raise ValueError("Reminder message must contain 1–1000 characters.")
        if due_at.tzinfo is None or due_at.utcoffset() is None:
            raise ValueError("due_at must include a timezone offset.")
        due_utc = due_at.astimezone(timezone.utc)
        if due_utc <= utc_now():
            raise ValueError("Reminder time must be in the future.")
        row = {
            "id": uuid.uuid4().hex[:16],
            "title": message[:80],
            "due_at": due_utc.isoformat(timespec="seconds"),
            "timezone": timezone_name,
            "message": message,
            "status": "pending",
            "attempts": 0,
            "created_at": iso_utc(),
            "processing_started_at": None,
            "next_attempt_at": None,
            "last_error": None,
        }
        with self._db() as db:
            db.execute(
                """INSERT INTO automations(id,title,due_at_utc,timezone,message,status,created_at)
                   VALUES(?,?,?,?,?,'pending',?)""",
                (row["id"], row["title"], row["due_at"], row["timezone"], row["message"], row["created_at"]),
            )
        return row

    def list_automations(self, limit: int = 100) -> list[dict]:
        with self._db() as db:
            rows = db.execute(
                """SELECT id,title,due_at_utc,timezone,message,status,attempts,created_at,fired_at,
                          processing_started_at,next_attempt_at,last_error
                   FROM automations ORDER BY due_at_utc LIMIT ?""",
                (max(1, min(limit, 500)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def cancel_automation(self, automation_id: str) -> bool:
        with self._db() as db:
            cursor = db.execute(
                "UPDATE automations SET status='cancelled',processing_started_at=NULL,next_attempt_at=NULL "
                "WHERE id=? AND status='pending'",
                (automation_id,),
            )
        return cursor.rowcount > 0

    def claim_due_automations(
        self, now: datetime | None = None, limit: int = 20,
        processing_lease_seconds: int = 60, max_attempts: int = 3,
    ) -> list[dict]:
        current = now or utc_now()
        stamp = iso_utc(current)
        stale_before = iso_utc(current - timedelta(seconds=processing_lease_seconds))
        claimed: list[dict] = []
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            # A process can exit after claiming a reminder but before recording
            # delivery. Requeue expired claims; stop retrying after the bounded
            # attempt budget. Old rows without a lease timestamp are recoverable.
            stale_rows = db.execute(
                """SELECT id,attempts FROM automations
                   WHERE status='processing'
                     AND (processing_started_at IS NULL OR processing_started_at<=?)""",
                (stale_before,),
            ).fetchall()
            for stale in stale_rows:
                if stale["attempts"] >= max_attempts:
                    db.execute(
                        """UPDATE automations SET status='failed',processing_started_at=NULL,
                           next_attempt_at=NULL,fired_at=?,last_error=COALESCE(
                               last_error,'Delivery interrupted; retry limit exhausted.')
                           WHERE id=? AND status='processing'""",
                        (stamp, stale["id"]),
                    )
                else:
                    db.execute(
                        """UPDATE automations SET status='pending',processing_started_at=NULL,
                           next_attempt_at=?,last_error=COALESCE(
                               last_error,'Previous delivery attempt was interrupted.')
                           WHERE id=? AND status='processing'""",
                        (stamp, stale["id"]),
                    )
            rows = db.execute(
                """SELECT * FROM automations
                   WHERE status='pending'
                     AND COALESCE(next_attempt_at,due_at_utc)<=?
                   ORDER BY COALESCE(next_attempt_at,due_at_utc),due_at_utc LIMIT ?""",
                (stamp, max(1, min(limit, 100))),
            ).fetchall()
            for row in rows:
                cursor = db.execute(
                    """UPDATE automations SET status='processing',attempts=attempts+1,
                       processing_started_at=?,next_attempt_at=NULL
                       WHERE id=? AND status='pending'""",
                    (stamp, row["id"]),
                )
                if cursor.rowcount:
                    item = dict(row)
                    item["status"] = "processing"
                    item["attempts"] = int(row["attempts"]) + 1
                    item["processing_started_at"] = stamp
                    item["next_attempt_at"] = None
                    claimed.append(item)
        return claimed

    def finish_automation(
        self, automation_id: str, success: bool, error: str | None = None,
        now: datetime | None = None, max_attempts: int = 3,
    ) -> str | None:
        current = now or utc_now()
        stamp = iso_utc(current)
        error_text = str(error)[:500] if error else None
        outcome = None
        with self._db() as db:
            row = db.execute(
                "SELECT attempts FROM automations WHERE id=? AND status='processing'",
                (automation_id,),
            ).fetchone()
            if row is None:
                return None
            attempts = int(row["attempts"])
            if success:
                outcome = "completed"
                db.execute(
                    """UPDATE automations SET status='completed',fired_at=?,
                       processing_started_at=NULL,next_attempt_at=NULL,last_error=NULL
                       WHERE id=? AND status='processing'""",
                    (stamp, automation_id),
                )
            elif attempts < max_attempts:
                outcome = "pending"
                delay_seconds = min(300, 15 * (2 ** max(0, attempts - 1)))
                next_attempt = iso_utc(current + timedelta(seconds=delay_seconds))
                db.execute(
                    """UPDATE automations SET status='pending',processing_started_at=NULL,
                       next_attempt_at=?,last_error=? WHERE id=? AND status='processing'""",
                    (next_attempt, error_text or "Delivery failed; retry scheduled.", automation_id),
                )
            else:
                outcome = "failed"
                db.execute(
                    """UPDATE automations SET status='failed',fired_at=?,
                       processing_started_at=NULL,next_attempt_at=NULL,last_error=?
                       WHERE id=? AND status='processing'""",
                    (stamp, error_text or "Delivery failed; retry limit exhausted.", automation_id),
                )
        if error_text:
            self.add_event("automation_failed", f"{automation_id}: {error_text}")
        return outcome

    def create_task(self, title: str, prompt: str, perseverance_mode: str = "balanced", duration_seconds: int | None = None, system_prompt: str = "", model: str = "", auto_start: bool = False, infer_duration: bool = True) -> dict:
        title = title.strip() if isinstance(title, str) else ""
        prompt = prompt.strip() if isinstance(prompt, str) else ""
        if not title or len(title) > 160:
            raise ValueError("Task title must contain 1–160 characters.")
        if not prompt:
            raise ValueError("Task prompt must not be empty.")
        # Multimodal Perseverance prompts contain opaque media references, not
        # binary payloads. Allow a bounded larger envelope while preserving the
        # legacy 12K text-prompt limit for ordinary tasks.
        from .multimodal import TASK_MESSAGES_PREFIX
        if prompt.startswith(TASK_MESSAGES_PREFIX):
            if len(prompt.encode("utf-8")) > 192 * 1024:
                raise ValueError("Multimodal task metadata exceeds the 192 KiB limit.")
        elif len(prompt) > 12000:
            raise ValueError("Task prompt must contain 1–12000 characters.")
        if perseverance_mode not in {"off", "balanced", "unlimited"}:
            raise ValueError("perseverance_mode must be off, balanced, or unlimited.")
        from .time_budget import parse_requested_duration
        if duration_seconds is None and infer_duration:
            duration_seconds = parse_requested_duration(prompt)
        if duration_seconds is not None and (type(duration_seconds) is not int or not 60 <= duration_seconds <= 604800):
            raise ValueError("duration_seconds must be between 60 seconds and 7 days.")
        if not isinstance(system_prompt, str) or len(system_prompt) > 12000:
            raise ValueError("system_prompt must be a string of at most 12000 characters.")
        if not isinstance(model, str) or len(model) > 240:
            raise ValueError("model must be a string of at most 240 characters.")
        if type(auto_start) is not bool:
            raise ValueError("auto_start must be a boolean.")
        stamp = iso_utc()
        row = {
            "id": uuid.uuid4().hex,
            "title": title,
            "prompt": prompt,
            "status": "queued",
            "perseverance_mode": perseverance_mode,
            "checkpoint": {},
            "result": None,
            "last_error": None,
            "pause_reason": None,
            "revision": 1,
            "attempts": 0,
            "created_at": stamp,
            "updated_at": stamp,
            "started_at": None,
            "completed_at": None,
            "requested_duration_seconds": duration_seconds,
            "deadline_at": None,
            "continue_until_deadline": bool(duration_seconds),
            "system_prompt": system_prompt,
            "model": model.strip(),
            "auto_start": auto_start,
            "model_calls": 0,
        }
        with self._db() as db:
            db.execute(
                """INSERT INTO tasks(
                    id,title,prompt,status,perseverance_mode,checkpoint_json,
                    revision,attempts,created_at,updated_at,requested_duration_seconds,
                    continue_until_deadline,system_prompt,model,auto_start
                ) VALUES(?,?,?,?,?,'{}',1,0,?,?,?,?,?,?,?)""",
                (row["id"], title, prompt, "queued", perseverance_mode, stamp, stamp,
                 duration_seconds, int(bool(duration_seconds)), system_prompt, model.strip(), int(auto_start)),
            )
        self.add_event("task_created", f'{row["id"]}: {title}')
        return row

    @staticmethod
    def _task_from_row(row: sqlite3.Row) -> dict:
        item = dict(row)
        item["checkpoint"] = json.loads(item.pop("checkpoint_json"))
        item.pop("lease_token", None)
        return item

    def get_task(self, task_id: str) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        return self._task_from_row(row) if row else None

    def list_tasks(self, status: str | None = None, limit: int = 50) -> list[dict]:
        if status is not None and status not in {"queued", "running", "paused", "completed", "failed", "cancelled"}:
            raise ValueError("Invalid task status.")
        with self._db() as db:
            if status is None:
                rows = db.execute("SELECT * FROM tasks ORDER BY updated_at DESC LIMIT ?", (max(1, min(limit, 200)),)).fetchall()
            else:
                rows = db.execute("SELECT * FROM tasks WHERE status=? ORDER BY updated_at DESC LIMIT ?", (status, max(1, min(limit, 200)))).fetchall()
        return [self._task_from_row(row) for row in rows]

    def enable_task_autostart(self, task_id: str) -> dict | None:
        """Persist that a queued task should be relaunched after service restart."""
        with self._db() as db:
            cursor = db.execute(
                "UPDATE tasks SET auto_start=1 WHERE id=? AND status IN ('queued','running','paused')",
                (task_id,),
            )
            if cursor.rowcount == 0:
                row = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
                return self._task_from_row(row) if row else None
        return self.get_task(task_id)

    def list_recoverable_tasks(self) -> list[dict]:
        """Return every running task and every resumable execution-slice pause."""
        with self._db() as db:
            rows = db.execute(
                "SELECT * FROM tasks WHERE status='running' OR "
                "(status='paused' AND pause_reason LIKE 'Execution slice%') OR "
                "(status='paused' AND auto_start=1 AND pause_reason LIKE 'Temporary provider failure;%') OR "
                "(status='queued' AND auto_start=1) "
                "ORDER BY updated_at ASC"
            ).fetchall()
        return [self._task_from_row(row) for row in rows]

    def save_task_checkpoint(self, task_id: str, checkpoint: dict, expected_revision: int | None = None) -> dict | None:
        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint must be a JSON object.")
        try:
            payload = json.dumps(checkpoint, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("Checkpoint must contain JSON-serializable values.") from exc
        if len(payload.encode("utf-8")) > 65536:
            raise ValueError("Checkpoint exceeds the 64 KiB limit.")
        stamp = iso_utc()
        with self._db() as db:
            query = "UPDATE tasks SET checkpoint_json=?,updated_at=?,revision=revision+1 WHERE id=? AND status='running'"
            params: list[Any] = [payload, stamp, task_id]
            if expected_revision is not None:
                query += " AND revision=?"
                params.append(expected_revision)
            cursor = db.execute(query, params)
            if cursor.rowcount != 1:
                return None
        self.add_event("task_checkpointed", task_id)
        return self.get_task(task_id)

    def transition_task(
        self, task_id: str, status: str, result: str | None = None,
        error: str | None = None, expected_revision: int | None = None,
    ) -> dict | None:
        allowed = {"queued", "running", "paused", "completed", "failed", "cancelled"}
        if status not in allowed:
            raise ValueError("Invalid task status.")
        if status == "completed" and (not isinstance(result, str) or not result.strip()):
            raise ValueError("A completed task must include a non-empty final result.")
        if result is not None and (not isinstance(result, str) or len(result) > 12000):
            raise ValueError("Task result must be at most 12000 characters.")
        if error is not None and (not isinstance(error, str) or len(error) > 2000):
            raise ValueError("Task error must be at most 2000 characters.")
        if status == "failed" and (not isinstance(error, str) or not error.strip()):
            raise ValueError("A failed task must include an error reason.")
        stamp = iso_utc()
        with self._db() as db:
            row = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
            if row is None:
                return None
            current = row["status"]
            if expected_revision is not None and row["revision"] != expected_revision:
                return None
            if status == current:
                return self._task_from_row(row)
            transitions = {
                "queued": {"running", "paused", "cancelled"},
                "running": {"paused", "completed", "failed", "cancelled"},
                "paused": {"queued", "running", "cancelled"},
                "failed": {"queued", "cancelled"},
                "completed": set(),
                "cancelled": set(),
            }
            if status not in transitions[current]:
                raise ValueError(f"Task cannot transition from {current} to {status}.")
            started_at = row["started_at"] or (stamp if status == "running" else None)
            completed_at = stamp if status in {"completed", "failed", "cancelled"} else None
            attempts_delta = 1 if status == "running" and current != "running" else 0
            next_error = error if status == "failed" else (None if status in {"queued", "running"} else row["last_error"])
            next_result = result if result is not None else row["result"]
            cursor = db.execute(
                """UPDATE tasks SET status=?,result=?,last_error=?,pause_reason=?,
                   revision=revision+1,attempts=attempts+?,updated_at=?,started_at=?,completed_at=?,
                   lease_token=CASE WHEN ?='running' THEN lease_token ELSE NULL END,
                   lease_until=CASE WHEN ?='running' THEN lease_until ELSE NULL END
                   WHERE id=? AND revision=?""",
                (status, next_result, next_error, error if status == "paused" else None,
                 attempts_delta, stamp, started_at, completed_at, status, status,
                 task_id, row["revision"]),
            )
            if cursor.rowcount != 1:
                return None
        self.add_event("task_" + status, task_id)
        return self.get_task(task_id)



    def append_task_event(self, task_id: str, event_type: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        """Persist a bounded, replayable event for live task observers."""
        if not isinstance(event_type, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,79}", event_type):
            raise ValueError("Invalid task event type.")
        if data is not None and not isinstance(data, dict):
            raise ValueError("Task event data must be a JSON object.")
        payload = json.dumps(data or {}, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if len(payload.encode("utf-8")) > 32768:
            raise ValueError("Task event payload exceeds 32 KiB.")
        row = {"task_id": task_id, "event_type": event_type, "data": json.loads(payload), "created_at": iso_utc()}
        with self._db() as db:
            exists = db.execute("SELECT 1 FROM tasks WHERE id=?", (task_id,)).fetchone()
            if exists is None:
                raise KeyError("Task not found.")
            cursor = db.execute(
                "INSERT INTO task_events(task_id,event_type,data_json,created_at) VALUES(?,?,?,?)",
                (task_id, event_type, payload, row["created_at"]),
            )
            row["seq"] = int(cursor.lastrowid)
            db.execute(
                "DELETE FROM task_events WHERE task_id=? AND seq <= "
                "(SELECT COALESCE(MAX(seq),0)-4000 FROM task_events WHERE task_id=?)",
                (task_id, task_id),
            )
        return row

    def task_event_bounds(self, task_id: str) -> dict[str, int | None]:
        with self._db() as db:
            row = db.execute(
                "SELECT MIN(seq) AS first_seq, MAX(seq) AS last_seq FROM task_events WHERE task_id=?",
                (task_id,),
            ).fetchone()
        return {"first_seq": row["first_seq"], "last_seq": row["last_seq"]}

    def list_task_events(self, task_id: str, after_seq: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        if type(after_seq) is not int or after_seq < 0:
            raise ValueError("after_seq must be a non-negative integer.")
        with self._db() as db:
            rows = db.execute(
                "SELECT seq,event_type,data_json,created_at FROM task_events "
                "WHERE task_id=? AND seq>? ORDER BY seq LIMIT ?",
                (task_id, after_seq, max(1, min(limit, 500))),
            ).fetchall()
        return [
            {"seq": row["seq"], "event_type": row["event_type"],
             "data": json.loads(row["data_json"]), "created_at": row["created_at"]}
            for row in rows
        ]

    def renew_task_lease(self, task_id: str, lease_token: str, lease_seconds: int = 180) -> bool:
        """Heartbeat only a still-live lease; cancelled or superseded workers cannot revive it."""
        if type(lease_seconds) is not int or not 60 <= lease_seconds <= 1800:
            raise ValueError("Task lease must be between 60 and 1800 seconds.")
        stamp = iso_utc()
        expires = iso_utc(utc_now() + timedelta(seconds=lease_seconds))
        with self._db() as db:
            cursor = db.execute(
                "UPDATE tasks SET lease_until=?,updated_at=? WHERE id=? AND status='running' "
                "AND lease_token=? AND lease_until>?",
                (expires, stamp, task_id, lease_token, stamp),
            )
        return cursor.rowcount == 1

    def claim_task(self, task_id: str, lease_seconds: int = 180) -> dict[str, Any] | None:
        """Atomically claim queued/paused work or recover an expired worker lease."""
        if type(lease_seconds) is not int or not 60 <= lease_seconds <= 1800:
            raise ValueError("Task lease must be between 60 and 1800 seconds.")
        now = utc_now()
        stamp = iso_utc(now)
        lease_until = iso_utc(now + timedelta(seconds=lease_seconds))
        token = uuid.uuid4().hex
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
            if row is None:
                return None
            if row["status"] == "running" and row["lease_until"] and row["lease_until"] > stamp:
                return {"claimed": False, "busy": True, **self._task_from_row(row)}
            if row["status"] not in {"queued", "paused", "running"}:
                return {"claimed": False, "terminal": True, **self._task_from_row(row)}
            if row["model_calls"] >= TASK_MODEL_CALL_CEILING:
                # Lifetime spend ceiling: refuse further slices and pause durably. The
                # operator must raise or clear the ceiling before the task can resume.
                reason = f"Perseverance total model-call ceiling reached ({TASK_MODEL_CALL_CEILING} calls). Task paused."
                db.execute(
                    """UPDATE tasks SET status='paused',pause_reason=?,lease_token=NULL,
                       lease_until=NULL,revision=revision+1,updated_at=?
                       WHERE id=? AND status IN ('queued','paused','running') AND revision=?""",
                    (reason, stamp, task_id, row["revision"]),
                )
                row = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
                return {"claimed": False, "exhausted": True, **self._task_from_row(row)}
            mode = row["perseverance_mode"]
            # An explicit work window is governed by its persisted deadline, not
            # by the ordinary lifetime slice cap. Each individual slice stays bounded.
            max_slices = None if row["requested_duration_seconds"] and mode != "off" else {"off": 1, "balanced": 5, "unlimited": None}.get(mode)
            if max_slices is not None and row["attempts"] >= max_slices:
                if row["status"] == "running":
                    reason = f"Perseverance {mode} execution-slice allowance was exhausted after an expired worker lease."
                    db.execute(
                        """UPDATE tasks SET status='paused',pause_reason=?,lease_token=NULL,
                           lease_until=NULL,revision=revision+1,updated_at=?
                           WHERE id=? AND status='running' AND revision=?""",
                        (reason, stamp, task_id, row["revision"]),
                    )
                    row = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
                return {"claimed": False, "exhausted": True, **self._task_from_row(row)}
            started_at = row["started_at"] or stamp
            deadline_at = row["deadline_at"]
            if deadline_at is None and row["requested_duration_seconds"]:
                deadline_at = iso_utc(now + timedelta(seconds=row["requested_duration_seconds"]))
            cursor = db.execute(
                """UPDATE tasks SET status='running',lease_token=?,lease_until=?,
                   revision=revision+1,attempts=attempts+1,updated_at=?,
                   started_at=COALESCE(started_at,?),deadline_at=COALESCE(deadline_at,?),
                   completed_at=NULL,last_error=NULL,pause_reason=NULL
                   WHERE id=? AND revision=?""",
                (token, lease_until, stamp, started_at, deadline_at, task_id, row["revision"]),
            )
            if cursor.rowcount != 1:
                return {"claimed": False, "busy": True, **self._task_from_row(row)}
            claimed = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        self.add_event("task_claimed", task_id)
        result = self._task_from_row(claimed)
        result["lease_token"] = token
        result["claimed"] = True
        return result

    def record_model_call(self, task_id: str, lease_token: str) -> bool:
        """Count one provider call against the task, fenced by the live lease token."""
        stamp = iso_utc()
        with self._db() as db:
            cursor = db.execute(
                "UPDATE tasks SET model_calls=model_calls+1 WHERE id=? AND status='running' "
                "AND lease_token=? AND lease_until>?",
                (task_id, lease_token, stamp),
            )
        return cursor.rowcount == 1

    def commit_task_step(
        self, task_id: str, lease_token: str, expected_revision: int,
        checkpoint: dict[str, Any], status: str = "running",
        result: str | None = None, error: str | None = None,
        lease_seconds: int = 900,
    ) -> dict[str, Any] | None:
        """Fence every executor write by lease token, lease expiry and revision."""
        if status not in {"running", "paused", "completed", "failed"}:
            raise ValueError("Invalid executor task status.")
        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint must be a JSON object.")
        try:
            payload = json.dumps(checkpoint, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Checkpoint must contain finite JSON values.") from exc
        if len(payload.encode("utf-8")) > 65536:
            raise ValueError("Checkpoint exceeds the 64 KiB limit.")
        if result is not None and (not isinstance(result, str) or len(result) > 12000):
            raise ValueError("Task result must be at most 12000 characters.")
        if status == "completed" and (not isinstance(result, str) or not result.strip()):
            raise ValueError("A completed task must include a non-empty final result.")
        if status == "failed" and (not isinstance(error, str) or not error.strip()):
            raise ValueError("A failed task must include an error reason.")
        if error is not None and (not isinstance(error, str) or len(error) > 2000):
            raise ValueError("Task error must be at most 2000 characters.")
        if type(lease_seconds) is not int or not 60 <= lease_seconds <= 1800:
            raise ValueError("Task lease must be between 60 and 1800 seconds.")
        stamp = iso_utc()
        next_lease = iso_utc(utc_now() + timedelta(seconds=lease_seconds)) if status == "running" else None
        with self._db() as db:
            cursor = db.execute(
                """UPDATE tasks SET checkpoint_json=?,status=?,result=COALESCE(?,result),
                   last_error=?,pause_reason=?,revision=revision+1,updated_at=?,completed_at=?,
                   lease_until=?,lease_token=?
                   WHERE id=? AND status='running' AND lease_token=? AND lease_until>?
                   AND revision=?""",
                (payload, status, result, error if status == "failed" else None,
                 error if status == "paused" else None, stamp,
                 stamp if status in {"completed", "failed"} else None,
                 next_lease, lease_token if status == "running" else None,
                 task_id, lease_token, stamp, expected_revision),
            )
            if cursor.rowcount != 1:
                return None
        self.add_event("task_" + status, task_id)
        return self.get_task(task_id)

    def claim_dream_run(
        self, task_id: str, source_revision: int, input_hash: str,
        lease_seconds: int = 300, max_attempts: int = 3,
    ) -> dict[str, Any]:
        """Atomically claim one idempotent dream run for a completed task revision."""
        if not isinstance(input_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", input_hash):
            raise ValueError("Dream input hash must be a SHA-256 hex digest.")
        if type(source_revision) is not int or source_revision < 1:
            raise ValueError("Dream source revision must be a positive integer.")
        if type(lease_seconds) is not int or not 30 <= lease_seconds <= 900:
            raise ValueError("Dream lease must be between 30 and 900 seconds.")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 5:
            raise ValueError("Dream max_attempts must be between 1 and 5.")
        now = utc_now()
        stamp = iso_utc(now)
        lease = iso_utc(now + timedelta(seconds=lease_seconds))
        lease_token = uuid.uuid4().hex
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            task = db.execute("SELECT status,revision FROM tasks WHERE id=?", (task_id,)).fetchone()
            if task is None:
                raise KeyError("Task not found.")
            if task["status"] != "completed":
                raise ValueError("Dream can only run against a completed task.")
            if task["revision"] != source_revision:
                raise ValueError("Task changed; refresh it before starting Dream.")
            row = db.execute(
                "SELECT * FROM dream_runs WHERE task_id=? AND source_revision=?",
                (task_id, source_revision),
            ).fetchone()
            if row is not None:
                if row["input_hash"] != input_hash:
                    raise ValueError("Dream input changed for this task revision; refusing ambiguous replay.")
                if row["status"] == "completed":
                    return {"claimed": False, "cached": True, **self._dream_from_row(row)}
                if row["status"] == "running" and row["lease_until"] > stamp:
                    return {"claimed": False, "busy": True, **self._dream_from_row(row)}
                if row["attempts"] >= max_attempts:
                    if row["status"] == "running":
                        db.execute(
                            """UPDATE dream_runs SET status='failed',error=?,updated_at=?,lease_until=?
                               WHERE id=? AND status='running' AND lease_until<=?""",
                            ("Dream worker lease expired and the attempt budget is exhausted.", stamp, stamp, row["id"], stamp),
                        )
                        row = db.execute("SELECT * FROM dream_runs WHERE id=?", (row["id"],)).fetchone()
                    return {"claimed": False, "exhausted": True, **self._dream_from_row(row)}
                db.execute(
                    """UPDATE dream_runs SET status='running',error=NULL,attempts=attempts+1,
                       lease_until=?,lease_token=?,updated_at=? WHERE id=?""",
                    (lease, lease_token, stamp, row["id"]),
                )
                claimed = db.execute("SELECT * FROM dream_runs WHERE id=?", (row["id"],)).fetchone()
            else:
                run_id = uuid.uuid4().hex
                db.execute(
                    """INSERT INTO dream_runs(
                       id,task_id,source_revision,input_hash,status,attempts,lease_until,lease_token,created_at,updated_at
                       ) VALUES(?,?,?,?, 'running',1,?,?,?,?)""",
                    (run_id, task_id, source_revision, input_hash, lease, lease_token, stamp, stamp),
                )
                claimed = db.execute("SELECT * FROM dream_runs WHERE id=?", (run_id,)).fetchone()
        self.add_event("dream_started", task_id)
        return {"claimed": True, "lease_token": lease_token, **self._dream_from_row(claimed)}

    @staticmethod
    def _dream_from_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item.pop("lease_token", None)
        item.pop("input_hash", None)
        item["output"] = json.loads(item.pop("output_json")) if item.get("output_json") else None
        return item

    def get_dream_run(self, run_id: str) -> dict[str, Any] | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM dream_runs WHERE id=?", (run_id,)).fetchone()
        return self._dream_from_row(row) if row else None

    def get_task_dream(self, task_id: str, source_revision: int | None = None) -> dict[str, Any] | None:
        with self._db() as db:
            if source_revision is None:
                row = db.execute(
                    "SELECT * FROM dream_runs WHERE task_id=? ORDER BY source_revision DESC LIMIT 1",
                    (task_id,),
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT * FROM dream_runs WHERE task_id=? AND source_revision=?",
                    (task_id, source_revision),
                ).fetchone()
        return self._dream_from_row(row) if row else None

    def finish_dream_run(self, run_id: str, lease_token: str, output: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(output, dict):
            raise ValueError("Dream output must be an object.")
        try:
            payload = json.dumps(output, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Dream output must be valid JSON.") from exc
        if len(payload.encode("utf-8")) > 32768:
            raise ValueError("Dream output exceeds the 32 KiB limit.")
        stamp = iso_utc()
        with self._db() as db:
            cursor = db.execute(
                """UPDATE dream_runs SET status='completed',output_json=?,error=NULL,
                   updated_at=?,lease_until=? WHERE id=? AND status='running'
                   AND lease_token=? AND lease_until>?""",
                (payload, stamp, stamp, run_id, lease_token, stamp),
            )
            if cursor.rowcount != 1:
                return None
            row = db.execute("SELECT * FROM dream_runs WHERE id=?", (run_id,)).fetchone()
        self.add_event("dream_completed", row["task_id"])
        return self._dream_from_row(row)

    def fail_dream_run(self, run_id: str, lease_token: str, error: str) -> dict[str, Any] | None:
        message = str(error)[:1000]
        stamp = iso_utc()
        with self._db() as db:
            cursor = db.execute(
                """UPDATE dream_runs SET status='failed',error=?,updated_at=?,lease_until=?
                   WHERE id=? AND status='running' AND lease_token=? AND lease_until>?""",
                (message, stamp, stamp, run_id, lease_token, stamp),
            )
            if cursor.rowcount != 1:
                return None
            row = db.execute("SELECT * FROM dream_runs WHERE id=?", (run_id,)).fetchone()
        self.add_event("dream_failed", f"{row['task_id']}: {message[:300]}")
        return self._dream_from_row(row)

    def add_event(self, event_type: str, content: str) -> dict[str, Any]:
        row = {"id": uuid.uuid4().hex, "event_type": event_type[:80], "content": content[:2000], "created_at": iso_utc()}
        with self._db() as db:
            db.execute(
                "INSERT INTO events(id,event_type,content,created_at) VALUES(?,?,?,?)",
                (row["id"], row["event_type"], row["content"], row["created_at"]),
            )
        return row

    def list_events(self, limit: int = 50) -> list[dict]:
        with self._db() as db:
            rows = db.execute(
                "SELECT * FROM events ORDER BY created_at DESC LIMIT ?",
                (max(1, min(limit, 200)),),
            ).fetchall()
        return [dict(row) for row in rows]
