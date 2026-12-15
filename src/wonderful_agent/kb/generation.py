import json
import os
import tempfile
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, Field

from .directory import DirectorySnapshot


class Generation(BaseModel):
    id: UUID
    index_name: str
    namespace: str
    embedding_model: str
    record_count: int = Field(gt=0)
    schema_version: int = 1


def generation_dir(root: Path, generation: UUID) -> Path:
    return root / str(generation)


def load_generation(root: Path, generation: UUID) -> tuple[Generation, DirectorySnapshot]:
    directory = generation_dir(root, generation)
    info = Generation.model_validate_json((directory / "generation.json").read_text(encoding="utf-8"))
    if info.id != generation or info.schema_version != 1:
        raise ValueError("Invalid generation metadata.")
    snapshot = DirectorySnapshot(directory / "directory.sqlite", generation, info.record_count)
    return info, snapshot


def load_active(root: Path, index_name: str, embedding_model: str,
                namespace_prefix: str) -> tuple[Generation, DirectorySnapshot]:
    active = json.loads((root / "active.json").read_text(encoding="utf-8"))
    info, snapshot = load_generation(root, UUID(active["generation"]))
    if (info.index_name != index_name or info.embedding_model != embedding_model
            or info.namespace != f"{namespace_prefix}-{info.id}"):
        raise ValueError("Published generation does not match configured index, namespace, or embedding model.")
    return info, snapshot


def publish(root: Path, generation: UUID) -> None:
    load_generation(root, generation)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as file:
            temporary = file.name
            json.dump({"generation": str(generation)}, file)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, root / "active.json")
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)
