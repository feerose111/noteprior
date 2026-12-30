"""SQLite storage.

subjects      (kind, subject_id) -> latest normalized fields and their input_hash
              kind = "person" (notes about a person) or "event" (event + occasion titles)
results       one result per (input_hash, model, prompt_version, categories_version,
              calibration_version, model_config_hash). Persons with the same notes share it.
model_cache   raw model answers per exact request (makes evaluate/calibrate/backfill re-runs cheap)
meta          'production:<kind>' = the result key downstream reads for that kind

A subject's prior is looked up by its current input_hash AND the full production key of its
kind, so results from different models, versions or kinds are never mixed.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Final, Self, cast

from .adapters import Answers
from .scorer import ClassificationResult, utc_now_iso

IN_MEMORY: Final = ":memory:"
LEGACY_PRODUCTION_KEY: Final = "production"

SCHEMA: Final = """
CREATE TABLE IF NOT EXISTS subjects (
  kind TEXT NOT NULL,
  subject_id TEXT NOT NULL,
  fields_json TEXT NOT NULL,
  input_hash TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (kind, subject_id)
);
CREATE TABLE IF NOT EXISTS results (
  input_hash TEXT NOT NULL,
  model TEXT NOT NULL,
  prompt_version TEXT NOT NULL,
  categories_version TEXT NOT NULL,
  calibration_version TEXT NOT NULL,
  model_config_hash TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('ok', 'no_signal', 'error')),
  result_json TEXT NOT NULL,
  meta_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  PRIMARY KEY (input_hash, model, prompt_version, categories_version, calibration_version,
               model_config_hash)
);
CREATE TABLE IF NOT EXISTS model_cache (
  request_key TEXT PRIMARY KEY,
  answers_json TEXT NOT NULL,
  latency_ms REAL NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

RESULT_KEY_CONDITION: Final = (
    "model=? AND prompt_version=? AND categories_version=? AND calibration_version=? "
    "AND model_config_hash=?"
)


@dataclass(frozen=True, slots=True)
class ResultKey:
    model: str
    prompt_version: str
    categories_version: str
    calibration_version: str
    model_config_hash: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)

    def as_parameters(self) -> tuple[str, str, str, str, str]:
        return (
            self.model,
            self.prompt_version,
            self.categories_version,
            self.calibration_version,
            self.model_config_hash,
        )


@dataclass(frozen=True)
class Subject:
    subject_id: str
    fields: Mapping[str, str]
    input_hash: str


@dataclass(frozen=True, slots=True)
class Coverage:
    subjects: int
    with_result: int  # non-error result under the key
    with_error: int  # error result under the key


def result_status(result: ClassificationResult) -> str:
    if result.get("error"):
        if result["scores"] is not None:
            raise ValueError("error results must not carry scores")
        return "error"
    return "no_signal" if result["no_signal"] else "ok"


class Store:
    """kind selects which subjects (person / event) this store reads and writes."""

    def __init__(self, path: Path | str, kind: str = "person") -> None:
        if str(path) != IN_MEMORY:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.kind = kind
        self.connection = sqlite3.connect(str(path))
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript(SCHEMA)
        self._migrate()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _migrate(self) -> None:
        """Older databases had a persons table and a single 'production' key."""
        has_persons_table = self.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name='persons'"
        ).fetchone()
        if has_persons_table:
            self.connection.execute(
                "INSERT OR IGNORE INTO subjects SELECT 'person', person_id, fields_json, "
                "input_hash, updated_at FROM persons"
            )
            self.connection.execute("DROP TABLE persons")
        self.connection.execute(
            "UPDATE OR IGNORE meta SET key=? WHERE key=?",
            ("production:person", LEGACY_PRODUCTION_KEY),
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    @property
    def _production_meta_key(self) -> str:
        return f"production:{self.kind}"

    # -- subjects (persons or events)
    def upsert_subject(self, subject_id: str, fields: Mapping[str, str], input_hash: str) -> None:
        self.connection.execute(
            "INSERT INTO subjects VALUES (?,?,?,?,?) ON CONFLICT(kind, subject_id) DO UPDATE SET "
            "fields_json=excluded.fields_json, input_hash=excluded.input_hash, "
            "updated_at=excluded.updated_at WHERE subjects.input_hash != excluded.input_hash",
            (
                self.kind,
                subject_id,
                json.dumps(dict(fields), ensure_ascii=False),
                input_hash,
                utc_now_iso(),
            ),
        )
        self.connection.commit()

    def subjects(self) -> tuple[Subject, ...]:
        rows = self.connection.execute(
            "SELECT subject_id, fields_json, input_hash FROM subjects WHERE kind=? "
            "ORDER BY subject_id",
            (self.kind,),
        )
        return tuple(
            Subject(subject_id, json.loads(fields_json), input_hash)
            for subject_id, fields_json, input_hash in rows
        )

    # -- results
    def get_result(self, input_hash: str, key: ResultKey) -> ClassificationResult | None:
        row = self.connection.execute(
            f"SELECT result_json FROM results WHERE input_hash=? AND {RESULT_KEY_CONDITION}",
            (input_hash, *key.as_parameters()),
        ).fetchone()
        # result_json is only ever written by put_result from a ClassificationResult.
        return cast("ClassificationResult", json.loads(row[0])) if row else None

    def put_result(
        self,
        key: ResultKey,
        result: ClassificationResult,
        meta: Mapping[str, object] | None = None,
    ) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                result["input_hash"],
                *key.as_parameters(),
                result_status(result),
                json.dumps(result, ensure_ascii=False),
                json.dumps(dict(meta or {})),
                result["created_at"],
            ),
        )
        self.connection.commit()

    def coverage(self, key: ResultKey) -> Coverage:
        query = (
            "SELECT COUNT(*), SUM(r.status IN ('ok','no_signal')), SUM(r.status='error') "
            "FROM subjects p LEFT JOIN results r ON r.input_hash=p.input_hash "
            "AND r.model=? AND r.prompt_version=? AND r.categories_version=? "
            "AND r.calibration_version=? AND r.model_config_hash=? WHERE p.kind=?"
        )
        subjects, with_result, with_error = self.connection.execute(
            query, (*key.as_parameters(), self.kind)
        ).fetchone()
        return Coverage(subjects or 0, with_result or 0, with_error or 0)

    # -- production pointer
    def set_production(self, key: ResultKey) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO meta VALUES (?, ?)",
            (self._production_meta_key, json.dumps(key.as_dict())),
        )
        self.connection.commit()

    def production(self) -> ResultKey | None:
        row = self.connection.execute(
            "SELECT value FROM meta WHERE key=?", (self._production_meta_key,)
        ).fetchone()
        return ResultKey(**json.loads(row[0])) if row else None

    def lookup(self, subject_id: str) -> ClassificationResult | None:
        """What downstream reads: the subject's result under its kind's production key, for its
        current fields. None (not stored, not computed) -> use the population prior; a result
        with scores null (no_signal or error) -> also the population prior."""
        key = self.production()
        row = self.connection.execute(
            "SELECT input_hash FROM subjects WHERE kind=? AND subject_id=?",
            (self.kind, subject_id),
        ).fetchone()
        if key is None or row is None:
            return None
        return self.get_result(row[0], key)

    # -- raw model answer cache (adapters.base.Cache)
    def get(self, request_key: str) -> tuple[Answers, float] | None:
        row = self.connection.execute(
            "SELECT answers_json, latency_ms FROM model_cache WHERE request_key=?",
            (request_key,),
        ).fetchone()
        return (json.loads(row[0]), row[1]) if row else None

    def put(self, request_key: str, answers: Answers, latency_ms: float) -> None:
        serializable = {name: dict(probabilities) for name, probabilities in answers.items()}
        self.connection.execute(
            "INSERT OR REPLACE INTO model_cache VALUES (?,?,?,?)",
            (request_key, json.dumps(serializable), latency_ms, utc_now_iso()),
        )
        self.connection.commit()
