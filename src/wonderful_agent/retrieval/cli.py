import argparse
import logging
import sys
from pathlib import Path

from ..config import Settings
from ..kb.generation import load_active
from .search import DoctorSearch

logger = logging.getLogger(__name__)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Manually query the doctor & clinic knowledge base.")
    parser.add_argument("--query", required=True, help="Free-text description of the patient's need.")
    parser.add_argument("--speciality")
    parser.add_argument("--location")
    parser.add_argument("--county")
    parser.add_argument("--language")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    settings = Settings()
    _configure_logging(settings.log_level)

    if not settings.openai_api_key or not settings.pinecone_api_key:
        logger.error("OPENAI_API_KEY and PINECONE_API_KEY must both be set.")
        sys.exit(1)

    generation, _ = load_active(Path(settings.generation_root), settings.pinecone_index_name,
                                settings.openai_embedding_model, settings.pinecone_namespace)
    search = DoctorSearch(settings, namespace=generation.namespace)
    results = search.search(
        query=args.query,
        speciality=args.speciality,
        location=args.location,
        county=args.county,
        language=args.language,
        top_k=args.top_k,
    )

    if not results:
        print("No matching doctors found.")
        return

    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. Dr. {result.first_name} {result.last_name} ({result.speciality}) "
            f"- score={result.score:.4f}\n"
            f"   {result.clinic_name}, {result.address}, {result.location} ({result.county})\n"
            f"   Phone: {result.phone} | Availability: {result.availability} | "
            f"Rating: {result.rating}/5"
        )


if __name__ == "__main__":
    main()
