import argparse
import logging
import sys

from pydantic import ValidationError

from ..config import Settings
from ..embedder import OpenAIEmbedder
from ..schema import DoctorRecord
from .datasource import JSONFileDataSource
from .pipeline import run_generation_path
from .vector_store import PineconeKnowledgeBase

logger = logging.getLogger(__name__)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )


def _dry_run(settings: Settings) -> int:
    datasource = JSONFileDataSource(settings.data_source_path)
    raw_records = list(datasource.fetch_records())
    valid, invalid = 0, 0
    for raw in raw_records:
        try:
            DoctorRecord.model_validate(raw)
            valid += 1
        except ValidationError as exc:
            invalid += 1
            logger.warning("Invalid record (email=%r): %s", raw.get("email"), exc)
    logger.info(
        "[dry-run] fetched=%d valid=%d invalid=%d (no embedding/upsert performed)",
        len(raw_records),
        valid,
        invalid,
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/refresh the doctor & clinic knowledge base.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch, validate and transform records only; skip embedding and Pinecone calls.",
    )
    args = parser.parse_args()

    settings = Settings()
    _configure_logging(settings.log_level)

    try:
        if args.dry_run:
            exit_code = _dry_run(settings)
        else:
            if not settings.openai_api_key or not settings.pinecone_api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY and PINECONE_API_KEY must both be set for a real run "
                    "(use --dry-run to validate data without them)."
                )

            datasource = JSONFileDataSource(settings.data_source_path)
            embedder = OpenAIEmbedder(
                api_key=settings.openai_api_key,
                model=settings.openai_embedding_model,
                batch_size=settings.embedding_batch_size,
            )
            vector_store = PineconeKnowledgeBase(
                api_key=settings.pinecone_api_key,
                index_name=settings.pinecone_index_name,
                namespace=settings.pinecone_namespace,
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region,
                upsert_batch_size=settings.upsert_batch_size,
            )

            result = run_generation_path(datasource, embedder, vector_store)
            logger.info(
                "Generation path complete: fetched=%d valid=%d invalid=%d upserted=%d deleted=%d",
                result.fetched,
                result.valid,
                result.invalid,
                result.upserted,
                result.deleted,
            )
            exit_code = 0
    except Exception:
        logger.exception("Generation path failed")
        exit_code = 1

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
