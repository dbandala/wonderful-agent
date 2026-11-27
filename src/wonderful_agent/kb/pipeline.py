import logging
from dataclasses import dataclass
from typing import Protocol

from pydantic import ValidationError

from ..schema import DoctorRecord
from .datasource import DataSource
from .transform import build_embedding_text, build_metadata, build_point_id

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    dimension: int | None

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class VectorStore(Protocol):
    def ensure_index(self, dimension: int) -> None: ...
    def upsert_batch(self, ids: list[str], vectors: list[list[float]], metadatas: list[dict]) -> None: ...
    def reconcile_deletions(self, current_ids: set[str]) -> int: ...


@dataclass
class IngestionResult:
    fetched: int
    valid: int
    invalid: int
    upserted: int
    deleted: int


def run_generation_path(
    datasource: DataSource,
    embedder: Embedder,
    vector_store: VectorStore,
) -> IngestionResult:
    raw_records = list(datasource.fetch_records())
    fetched = len(raw_records)

    valid_records: list[DoctorRecord] = []
    invalid = 0
    for raw in raw_records:
        try:
            valid_records.append(DoctorRecord.model_validate(raw))
        except ValidationError as exc:
            invalid += 1
            logger.warning("Skipping invalid record (email=%r): %s", raw.get("email"), exc)

    if not valid_records:
        # Guard against a transient/empty fetch wiping out the entire index
        # via reconciliation below.
        raise RuntimeError(
            f"No valid records to ingest (fetched={fetched}, invalid={invalid}); aborting run."
        )

    ids = [build_point_id(record) for record in valid_records]
    texts = [build_embedding_text(record) for record in valid_records]
    metadatas = [build_metadata(record, text) for record, text in zip(valid_records, texts)]

    vectors = embedder.embed_batch(texts)

    vector_store.ensure_index(embedder.dimension)
    vector_store.upsert_batch(ids, vectors, metadatas)
    deleted = vector_store.reconcile_deletions(set(ids))

    return IngestionResult(
        fetched=fetched,
        valid=len(valid_records),
        invalid=invalid,
        upserted=len(ids),
        deleted=deleted,
    )
