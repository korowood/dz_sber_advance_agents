"""Очередь подтверждённой записи: publish, reserve, сохранить результат, ack."""

import json
import sqlite3
import uuid
from pathlib import Path

from scout_agent.config import QUEUE_CAPACITY, QUEUE_MAX_ATTEMPTS
from scout_agent.errors import PolicyError


class CommandQueue:
    """Надёжный контур одного внешнего эффекта — сохранения скаутского отчёта."""

    def __init__(self, path: Path, *, capacity: int = QUEUE_CAPACITY, max_attempts: int = QUEUE_MAX_ATTEMPTS):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity должен быть положительным целым")
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("max_attempts должен быть положительным целым")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self.business_inserts = 0
        self._ensure(capacity, max_attempts)

    def publish(self, *, idempotency_key: str, payload: dict, priority: int = 5) -> dict:
        """Принимает бизнес-команду. Тот же ключ с тем же телом не создаёт второе сообщение."""
        if not isinstance(idempotency_key, str) or not idempotency_key.strip():
            raise ValueError("idempotency_key должен быть непустой строкой")
        if type(priority) is not int or not 0 <= priority <= 9:
            raise ValueError("priority: целое от 0 (срочно) до 9")
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self._conn:
            prior = self._conn.execute(
                "SELECT * FROM commands WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if prior is not None:
                if prior["payload"] != encoded:
                    raise ValueError("Один idempotency key использован для разных команд")
                return {
                    "status": "duplicate",
                    "message_id": prior["message_id"],
                    "state": prior["state"],
                }
            pending = self._conn.execute(
                """
                SELECT COUNT(*) AS n FROM commands
                WHERE state IN ('queued', 'reserved', 'result_saved')
                """
            ).fetchone()["n"]
            capacity = self._conn.execute("SELECT capacity FROM meta WHERE id = 1").fetchone()["capacity"]
            if pending >= capacity:
                self._event(None, "rejected_overload")
                return {"status": "rejected_overload", "message_id": None, "state": None}
            message_id = uuid.uuid4().hex
            self._conn.execute(
                """
                INSERT INTO commands
                (message_id, idempotency_key, payload, priority, state, attempts, created_seq)
                VALUES (?, ?, ?, ?, 'queued', 0, ?)
                """,
                (message_id, idempotency_key, encoded, priority, self._next_seq()),
            )
            self._event(message_id, "publish")
            return {"status": "accepted", "message_id": message_id, "state": "queued"}

    def reserve(self, message_id: str | None = None) -> dict | None:
        """Берёт в аренду команду. Без message_id выбирает по приоритету."""
        with self._conn:
            if message_id is None:
                row = self._conn.execute(
                    """
                    SELECT * FROM commands
                    WHERE lease_token IS NULL AND state IN ('queued', 'result_saved')
                    ORDER BY priority ASC, created_seq ASC
                    LIMIT 1
                    """
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT * FROM commands
                    WHERE message_id = ?
                      AND lease_token IS NULL
                      AND state IN ('queued', 'result_saved')
                    """,
                    (message_id,),
                ).fetchone()
            if row is None:
                return None
            token = uuid.uuid4().hex
            new_state = "result_saved" if row["state"] == "result_saved" else "reserved"
            self._conn.execute(
                "UPDATE commands SET lease_token = ?, state = ? WHERE message_id = ?",
                (token, new_state, row["message_id"]),
            )
            self._event(row["message_id"], "reserve")
            return {
                "message_id": row["message_id"],
                "token": token,
                "state_at_reserve": row["state"],
                "payload": json.loads(row["payload"]),
                "priority": row["priority"],
                "idempotency_key": row["idempotency_key"],
            }

    def save_result(self, lease: dict) -> dict:
        """Сохраняет бизнес-результат до ack. Повторная вставка того же ключа не создаёт вторую строку."""
        with self._conn:
            row = self._owned(lease)
            if row["state"] != "reserved":
                raise PolicyError("сохранение результата доступно только из аренды")
            report_id, inserted = self._archive(row["idempotency_key"], row["payload"])
            result = {"report_id": report_id, "inserted": inserted}
            self._conn.execute(
                """
                UPDATE commands SET state = 'result_saved', result_json = ?
                WHERE message_id = ? AND lease_token = ?
                """,
                (json.dumps(result, ensure_ascii=False), lease["message_id"], lease["token"]),
            )
            self._event(lease["message_id"], "result_saved")
            return result

    def ack(self, lease: dict) -> None:
        """Подтверждает, что результат уже сохранён. Саму запись отчёта не повторяет."""
        with self._conn:
            row = self._owned(lease)
            if row["state"] != "result_saved":
                raise PolicyError("ack возможен только после сохранения результата")
            self._conn.execute(
                """
                UPDATE commands SET state = 'acked', lease_token = NULL
                WHERE message_id = ? AND lease_token = ?
                """,
                (lease["message_id"], lease["token"]),
            )
            self._event(lease["message_id"], "ack")

    def crash_before_ack(self, lease: dict) -> None:
        """Имитирует гибель процесса после сохранения результата и до ack."""
        with self._conn:
            row = self._owned(lease)
            if row["state"] != "result_saved":
                raise PolicyError("сбой до ack возможен только после сохранения результата")
            self._conn.execute(
                """
                UPDATE commands SET lease_token = NULL
                WHERE message_id = ? AND lease_token = ?
                """,
                (lease["message_id"], lease["token"]),
            )
            self._event(lease["message_id"], "crashed")

    def fail_attempt(self, lease: dict) -> str:
        """Учитывает временный сбой. После лимита попыток команда уходит в DLQ."""
        with self._conn:
            row = self._owned(lease)
            if row["state"] != "reserved":
                raise PolicyError("повтор доступен только из аренды")
            attempts = row["attempts"] + 1
            limit = self._conn.execute("SELECT max_attempts FROM meta WHERE id = 1").fetchone()["max_attempts"]
            if attempts >= limit:
                state = "dead_letter"
                kind = "dead_letter"
            else:
                state = "queued"
                kind = "retry"
            self._conn.execute(
                """
                UPDATE commands
                SET attempts = ?, state = ?, lease_token = NULL
                WHERE message_id = ? AND lease_token = ?
                """,
                (attempts, state, lease["message_id"], lease["token"]),
            )
            self._event(lease["message_id"], kind)
            return state

    def process(self, lease: dict, *, crash_after_save: bool = False) -> str:
        """Доводит арендованную команду до ack либо оставляет её после сбоя."""
        if lease["state_at_reserve"] == "result_saved":
            self.ack(lease)
            return "acked_without_repeat"
        if lease["payload"].get("mode") == "always_fail":
            return self.fail_attempt(lease)
        self.save_result(lease)
        if crash_after_save:
            self.crash_before_ack(lease)
            return "crashed_before_ack"
        self.ack(lease)
        return "acked"

    def find_report(self, report_id: str) -> dict | None:
        """Ищет уже сохранённый отчёт по идентификатору, без тела и без секретов."""
        row = self._conn.execute(
            "SELECT report_id, idempotency_key FROM archive WHERE report_id = ?",
            (report_id,),
        ).fetchone()
        if row is None:
            return None
        return {"report_id": row["report_id"], "idempotency_key": row["idempotency_key"]}

    def journal(self, message_id: str | None = None) -> list[str]:
        """Возвращает виды событий по порядку, без полезной нагрузки."""
        if message_id is None:
            rows = self._conn.execute("SELECT kind FROM events ORDER BY id").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT kind FROM events WHERE message_id = ? ORDER BY id",
                (message_id,),
            ).fetchall()
        return [row["kind"] for row in rows]

    def command_count(self) -> int:
        """Число команд в очереди, включая завершённые."""
        return self._conn.execute("SELECT COUNT(*) AS n FROM commands").fetchone()["n"]

    def archive_count(self) -> int:
        """Число строк архива. Повторная доставка не должна его увеличивать."""
        return self._conn.execute("SELECT COUNT(*) AS n FROM archive").fetchone()["n"]

    def state_of(self, message_id: str) -> str:
        """Текущее состояние одного сообщения."""
        row = self._conn.execute(
            "SELECT state FROM commands WHERE message_id = ?",
            (message_id,),
        ).fetchone()
        if row is None:
            raise KeyError(message_id)
        return row["state"]

    def _owned(self, lease: dict):
        row = self._conn.execute(
            "SELECT * FROM commands WHERE message_id = ?",
            (lease["message_id"],),
        ).fetchone()
        if row is None or row["lease_token"] != lease["token"]:
            raise PolicyError("устаревшая аренда")
        return row

    def _archive(self, idempotency_key: str, payload_text: str) -> tuple[str, bool]:
        existing = self._conn.execute(
            "SELECT report_id FROM archive WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing is not None:
            return existing["report_id"], False
        body = json.loads(payload_text)
        report_id = body["report_id"]
        self._conn.execute(
            "INSERT INTO archive (idempotency_key, report_id, body) VALUES (?, ?, ?)",
            (idempotency_key, report_id, payload_text),
        )
        self.business_inserts += 1
        return report_id, True

    def _next_seq(self) -> int:
        current = self._conn.execute("SELECT seq FROM meta WHERE id = 1").fetchone()["seq"]
        updated = current + 1
        self._conn.execute("UPDATE meta SET seq = ? WHERE id = 1", (updated,))
        return updated

    def _event(self, message_id: str | None, kind: str) -> None:
        self._conn.execute(
            "INSERT INTO events (message_id, kind, created_seq) VALUES (?, ?, ?)",
            (message_id, kind, self._next_seq()),
        )

    def _ensure(self, capacity: int, max_attempts: int) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                capacity INTEGER NOT NULL,
                max_attempts INTEGER NOT NULL,
                seq INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS commands (
                message_id TEXT PRIMARY KEY,
                idempotency_key TEXT NOT NULL UNIQUE,
                payload TEXT NOT NULL,
                priority INTEGER NOT NULL,
                state TEXT NOT NULL,
                lease_token TEXT,
                attempts INTEGER NOT NULL DEFAULT 0,
                result_json TEXT,
                created_seq INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id TEXT,
                kind TEXT NOT NULL,
                created_seq INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS archive (
                idempotency_key TEXT PRIMARY KEY,
                report_id TEXT NOT NULL,
                body TEXT NOT NULL
            );
            """
        )
        existing = self._conn.execute("SELECT id FROM meta WHERE id = 1").fetchone()
        if existing is None:
            self._conn.execute(
                "INSERT INTO meta (id, capacity, max_attempts, seq) VALUES (1, ?, ?, 0)",
                (capacity, max_attempts),
            )
            self._conn.commit()
