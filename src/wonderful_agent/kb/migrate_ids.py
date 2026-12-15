import argparse
import json
import os
import tempfile
from pathlib import Path
from uuid import uuid4

from ..schema import SourceDoctorRecord
from .datasource import JSONFileDataSource


def migrate(source: Path, destination: Path) -> int:
    if source.resolve() == destination.resolve():
        raise ValueError("Source and destination must be different files.")
    records = list(JSONFileDataSource(source).fetch_records())
    if not records:
        raise ValueError("The source is empty.")
    if any("record_id" in record for record in records):
        raise ValueError("Source already contains record IDs; refusing to reassign them.")
    migrated = [
        SourceDoctorRecord.model_validate({**record, "record_id": str(uuid4())}).model_dump(mode="json")
        for record in records
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         delete=False) as file:
            temporary = file.name
            json.dump(migrated, file, ensure_ascii=False, separators=(",", ":"))
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            os.unlink(temporary)
    return len(migrated)


def main() -> None:
    parser = argparse.ArgumentParser(description="Assign persistent IDs to a copy of a legacy dataset.")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    count = migrate(args.source, args.destination)
    print(f"Migrated {count} records; the original file was not modified.")


if __name__ == "__main__":
    main()
