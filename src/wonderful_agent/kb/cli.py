import argparse
import logging
import sys
from pathlib import Path
from uuid import UUID, uuid4

from ..config import Settings
from ..embedder import OpenAIEmbedder
from .datasource import JSONFileDataSource
from .directory import DirectorySnapshot
from .generation import Generation, generation_dir, load_generation, publish
from .pipeline import run_generation_path, validate_source
from .vector_store import PineconeKnowledgeBase

logger = logging.getLogger(__name__)


def store_for(settings: Settings, namespace: str) -> PineconeKnowledgeBase:
    if not settings.pinecone_api_key:
        raise ValueError("PINECONE_API_KEY is required.")
    return PineconeKnowledgeBase(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index_name,
        namespace=namespace,
        cloud=settings.pinecone_cloud,
        region=settings.pinecone_region,
        upsert_batch_size=settings.upsert_batch_size,
    )


def promote(settings: Settings, generation: UUID) -> None:
    root = Path(settings.generation_root)
    info, snapshot = load_generation(root, generation)
    if (info.index_name != settings.pinecone_index_name
            or info.embedding_model != settings.openai_embedding_model
            or info.namespace != f"{settings.pinecone_namespace}-{generation}"):
        raise ValueError("Generation does not match configured index, namespace, or embedding model.")
    store = store_for(settings, info.namespace)
    store.attach_index()
    store.verify(snapshot.ids(), snapshot.samples(), str(generation))
    publish(root, generation)


def stage(settings: Settings) -> UUID:
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required.")
    datasource = JSONFileDataSource(settings.data_source_path)
    root = Path(settings.generation_root)
    generation = uuid4()
    directory = generation_dir(root, generation)
    directory.mkdir(parents=True, exist_ok=False)
    namespace = f"{settings.pinecone_namespace}-{generation}"
    store = store_for(settings, namespace)
    embedder = OpenAIEmbedder(
        api_key=settings.openai_api_key,
        model=settings.openai_embedding_model,
        batch_size=settings.embedding_batch_size,
    )
    result = run_generation_path(datasource, embedder, store, directory / "directory.sqlite",
                                 generation, settings.embedding_batch_size)
    snapshot = DirectorySnapshot(directory / "directory.sqlite", generation, result.valid)
    store.verify(snapshot.ids(), snapshot.samples(), str(generation))
    info = Generation(id=generation, index_name=settings.pinecone_index_name, namespace=namespace,
                      embedding_model=settings.openai_embedding_model, record_count=result.valid)
    (directory / "generation.json").write_text(info.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Staged generation %s with %d records.", generation, result.valid)
    return generation


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage or publish a directory generation.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="Validate source without provider calls.")
    action.add_argument("--promote", type=UUID, help="Verify and publish an existing generation.")
    parser.add_argument("--publish", action="store_true", help="Publish after staging and verification.")
    args = parser.parse_args()
    if args.publish and (args.dry_run or args.promote):
        parser.error("--publish is only valid when staging.")
    settings = Settings()
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s: %(message)s",
                        stream=sys.stdout)
    try:
        if args.dry_run:
            records = validate_source(JSONFileDataSource(settings.data_source_path))
            logger.info("Validated %d records with unique IDs; no provider calls made.", len(records))
        elif args.promote:
            promote(settings, args.promote)
            logger.info("Published generation %s.", args.promote)
        else:
            generation = stage(settings)
            if args.publish:
                promote(settings, generation)
                logger.info("Published generation %s.", generation)
            else:
                logger.info("To publish, run ingest-kb --promote %s", generation)
    except Exception:
        logger.exception("Generation operation failed; the active generation was not changed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
