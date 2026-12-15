from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import UUID

from pydantic import ValidationError

from ..schema import SourceDoctorRecord
from ..normalization import normalize_filter
from .datasource import DataSource
from .directory import build_snapshot
from .transform import build_embedding_text, build_metadata, build_point_id


class Embedder(Protocol):
    dimension: int | None

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class VectorStore(Protocol):
    def ensure_index(self, dimension: int) -> None: ...
    def upsert_batch(self, ids: list[str], vectors: list[list[float]], metadatas: list[dict]) -> None: ...


@dataclass
class IngestionResult:
    fetched: int
    valid: int
    upserted: int


def validate_source(datasource: DataSource) -> list[SourceDoctorRecord]:
    raw_records = list(datasource.fetch_records())
    if not raw_records:
        raise ValueError("Source is empty; refusing to stage a generation.")
    records: list[SourceDoctorRecord] = []
    seen: set[UUID] = set()
    for position, raw in enumerate(raw_records, start=1):
        try:
            record = SourceDoctorRecord.model_validate(raw)
        except ValidationError as exc:
            raise ValueError(f"Invalid source record at position {position}.") from exc
        if record.record_id in seen:
            raise ValueError(f"Duplicate record ID at position {position}.")
        try:
            normalize_filter(record.speciality, speciality=True)
            normalize_filter(record.location)
            normalize_filter(record.county)
            for language in record.languages:
                normalize_filter(language)
        except ValueError as exc:
            raise ValueError(f"Invalid filter field at position {position}.") from exc
        seen.add(record.record_id)
        records.append(record)
    return records


def run_generation_path(
    datasource: DataSource,
    embedder: Embedder,
    vector_store: VectorStore,
    snapshot_path: Path,
    generation: UUID,
    batch_size: int = 100,
) -> IngestionResult:
    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")
    records = validate_source(datasource)
    build_snapshot(snapshot_path, generation, records)
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        texts = [build_embedding_text(record) for record in batch]
        vectors = embedder.embed_batch(texts)
        if len(vectors) != len(batch) or not embedder.dimension:
            raise ValueError("Embedding response did not match the source batch.")
        if start == 0:
            vector_store.ensure_index(embedder.dimension)
        vector_store.upsert_batch(
            [build_point_id(record) for record in batch], vectors,
            [build_metadata(record, text, generation) for record, text in zip(batch, texts)],
        )
    return IngestionResult(
        fetched=len(records),
        valid=len(records),
        upserted=len(records),
    )
