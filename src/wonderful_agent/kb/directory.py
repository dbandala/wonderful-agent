import sqlite3
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel

from ..normalization import normalize_filter
from ..schema import SourceDoctorRecord


class CityPage(BaseModel):
    generation: UUID
    speciality: str
    cities: list[str]
    next_after: str | None = None


def build_snapshot(path: Path, generation: UUID, records: list[SourceDoctorRecord]) -> None:
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE generation (id TEXT NOT NULL, record_count INTEGER NOT NULL);
            CREATE TABLE records (
                record_id TEXT PRIMARY KEY,
                speciality_normalized TEXT NOT NULL,
                location_normalized TEXT NOT NULL,
                location TEXT NOT NULL
            );
            CREATE INDEX city_lookup ON records(speciality_normalized, location_normalized, location);
        """)
        connection.execute("INSERT INTO generation VALUES (?, ?)", (str(generation), len(records)))
        connection.executemany(
            "INSERT INTO records VALUES (?, ?, ?, ?)",
            [
                (str(record.record_id), normalize_filter(record.speciality, speciality=True),
                 normalize_filter(record.location), record.location)
                for record in records
            ],
        )


class DirectorySnapshot:
    def __init__(self, path: Path, generation: UUID, record_count: int) -> None:
        self.path = path.resolve(strict=True)
        self.generation = generation
        with self._connect() as connection:
            row = connection.execute("SELECT id, record_count FROM generation").fetchone()
            actual = connection.execute("SELECT COUNT(*) FROM records").fetchone()
        if row != (str(generation), record_count) or actual != (record_count,):
            raise ValueError("Directory snapshot does not match the published generation.")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)

    def ids(self) -> set[str]:
        with self._connect() as connection:
            return {row[0] for row in connection.execute("SELECT record_id FROM records")}

    def samples(self) -> dict[str, tuple[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT record_id, speciality_normalized, location_normalized "
                "FROM records ORDER BY record_id LIMIT 5"
            ).fetchall()
        return {row[0]: (row[1], row[2]) for row in rows}

    def cities(self, speciality: str, after: str | None = None, limit: int = 100) -> CityPage:
        normalized = normalize_filter(speciality, speciality=True)
        if not 1 <= limit <= 100:
            raise ValueError("City page size must be between 1 and 100.")
        if after is not None and (not after or len(after) > 200 or normalize_filter(after) != after):
            raise ValueError("Invalid city continuation.")
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT location_normalized, MIN(location) FROM records
                   WHERE speciality_normalized = ? AND location_normalized > ?
                   GROUP BY location_normalized ORDER BY location_normalized LIMIT ?""",
                (normalized, after or "", limit + 1),
            ).fetchall()
        has_more = len(rows) > limit
        page = rows[:limit]
        return CityPage(generation=self.generation, speciality=normalized, cities=[row[1] for row in page],
                        next_after=page[-1][0] if has_more else None)
