"""Клубный реестр игроков. Инструменты читают текущие строки SQLite, а не константы."""

import json
import sqlite3
from pathlib import Path

from scout_agent.config import SEED_PATH
from scout_agent.errors import TransientError


class Registry:
    """Источник актуальных сведений о статистике и контрактах."""

    def __init__(self, path: Path, *, seed: bool = False, seed_path: Path = SEED_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self.service_calls = 0
        self._failures: dict[str, int] = {}
        self._ensure_schema()
        if seed and self._count() == 0:
            self._load_seed(seed_path)

    def fail_next(self, tool_name: str, times: int) -> None:
        """Назначает число временных сбоев перед успешным чтением инструмента."""
        if type(times) is not int or times < 0:
            raise ValueError("times должен быть неотрицательным целым")
        self._failures[tool_name] = times

    def search(self, *, position: str, max_budget: int, league: str, min_minutes: int) -> dict:
        """Возвращает игроков, которые сейчас проходят фильтр бюджета и минут."""
        self._touch("search_players")
        version = self.version()
        rows = self._conn.execute(
            """
            SELECT p.player_id, p.name, p.position, s.minutes,
                   c.wage_per_year, c.status AS contract_status
            FROM players p
            JOIN season_stats s ON s.player_id = p.player_id
            JOIN contracts c ON c.player_id = p.player_id
            WHERE p.position = ?
              AND p.league = ?
              AND s.minutes >= ?
              AND (c.status != 'known' OR c.wage_per_year <= ?)
            ORDER BY s.minutes DESC, p.player_id ASC
            LIMIT 3
            """,
            (position, league, min_minutes, max_budget),
        ).fetchall()
        return {
            "status": "ok",
            "registry_version": version,
            "players": [
                {
                    "player_id": row["player_id"],
                    "name": row["name"],
                    "position": row["position"],
                    "minutes": row["minutes"],
                    "wage_per_year": row["wage_per_year"],
                    "contract_status": row["contract_status"],
                }
                for row in rows
            ],
        }

    def dossier(self, *, player_id: str) -> dict:
        """Возвращает текущее досье: сезонную статистику и срез контракта с источниками."""
        self._touch("get_player_dossier")
        version = self.version()
        row = self._conn.execute(
            """
            SELECT p.player_id, p.name, p.position, p.age, p.league, p.club,
                   s.season, s.minutes, s.points, s.assists, s.source_id AS stats_source_id,
                   c.wage_per_year, c.expires, c.status AS contract_status,
                   c.source_id AS contract_source_id
            FROM players p
            JOIN season_stats s ON s.player_id = p.player_id
            JOIN contracts c ON c.player_id = p.player_id
            WHERE p.player_id = ?
            """,
            (player_id,),
        ).fetchone()
        if row is None:
            return {
                "status": "not_found",
                "player_id": player_id,
                "registry_version": version,
            }
        return {
            "status": "found",
            "player_id": row["player_id"],
            "name": row["name"],
            "position": row["position"],
            "age": row["age"],
            "league": row["league"],
            "club": row["club"],
            "registry_version": version,
            "stats": {
                "season": row["season"],
                "minutes": row["minutes"],
                "points": row["points"],
                "assists": row["assists"],
                "source_id": row["stats_source_id"],
            },
            "contract": {
                "status": row["contract_status"],
                "wage_per_year": row["wage_per_year"],
                "expires": row["expires"],
                "source_id": row["contract_source_id"],
            },
        }

    def set_wage(self, player_id: str, wage: int) -> None:
        """Меняет зарплату в реестре и поднимает версию, чтобы чтение увидело новое значение."""
        if type(wage) is not int or wage < 0:
            raise ValueError("wage должен быть неотрицательным целым")
        with self._conn:
            current = self.version()
            if "+" in current:
                base, revision = current.split("+", 1)
                updated = f"{base}+{int(revision) + 1}"
            else:
                updated = current + "+1"
            self._conn.execute(
                """
                UPDATE contracts
                SET wage_per_year = ?, status = 'known'
                WHERE player_id = ?
                """,
                (wage, player_id),
            )
            self._conn.execute("UPDATE registry_meta SET version = ? WHERE id = 1", (updated,))

    def version(self) -> str:
        """Текущая версия реестра."""
        return self._conn.execute("SELECT version FROM registry_meta WHERE id = 1").fetchone()["version"]

    def _touch(self, tool_name: str) -> None:
        self.service_calls += 1
        left = self._failures.get(tool_name, 0)
        if left > 0:
            self._failures[tool_name] = left - 1
            raise TransientError(f"временный сбой {tool_name}")

    def _count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) AS n FROM players").fetchone()["n"]

    def _ensure_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS registry_meta (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                version TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS players (
                player_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                position TEXT NOT NULL,
                age INTEGER NOT NULL,
                league TEXT NOT NULL,
                club TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS season_stats (
                player_id TEXT PRIMARY KEY,
                season TEXT NOT NULL,
                minutes INTEGER NOT NULL,
                points INTEGER NOT NULL,
                assists INTEGER NOT NULL,
                source_id TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS contracts (
                player_id TEXT PRIMARY KEY,
                wage_per_year INTEGER,
                expires TEXT,
                status TEXT NOT NULL,
                source_id TEXT NOT NULL
            );
            """
        )

    def _load_seed(self, seed_path: Path) -> None:
        payload = json.loads(seed_path.read_text(encoding="utf-8"))
        season = payload["season"]
        stats_source = "https://www.basketball-reference.com/leagues/NBA_2024_totals.html"
        contract_source = "https://hoopshype.com/salaries/players/2023-2024/"
        with self._conn:
            self._conn.execute(
                "INSERT INTO registry_meta (id, version) VALUES (1, ?)",
                (payload["registry_version"],),
            )
            for player in payload["players"]:
                self._conn.execute(
                    """
                    INSERT INTO players (player_id, name, position, age, league, club)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        player["player_id"],
                        player["name"],
                        player["position"],
                        player["age"],
                        player["league"],
                        player["club"],
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO season_stats
                    (player_id, season, minutes, points, assists, source_id)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        player["player_id"],
                        season,
                        player["minutes"],
                        player["points"],
                        player["assists"],
                        stats_source,
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO contracts
                    (player_id, wage_per_year, expires, status, source_id)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        player["player_id"],
                        player["wage_per_year"],
                        player["expires"],
                        player["contract_status"],
                        contract_source,
                    ),
                )
