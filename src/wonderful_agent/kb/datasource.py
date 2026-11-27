import json
from pathlib import Path
from typing import Iterable, Protocol


class DataSource(Protocol):
    def fetch_records(self) -> Iterable[dict]: ...


class JSONFileDataSource:
    """Stand-in for a live feed/API/DB: reads the current doctor/clinic
    records from a local JSON file each time it's called."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def fetch_records(self) -> Iterable[dict]:
        with self._path.open(encoding="utf-8") as f:
            return json.load(f)
