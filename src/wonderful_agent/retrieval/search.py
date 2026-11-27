from ..config import Settings
from ..embedder import OpenAIEmbedder
from ..pinecone_client import build_client, get_index
from ..schema import DoctorRecord


class DoctorSearchResult(DoctorRecord):
    score: float


def build_metadata_filter(
    speciality: str | None = None,
    location: str | None = None,
    county: str | None = None,
    language: str | None = None,
) -> dict | None:
    """Exact-match filter for structured fields. Returns None (no filter,
    pure semantic search) when none of the fields are given."""
    filter_: dict = {}
    if speciality:
        filter_["speciality"] = {"$eq": speciality}
    if location:
        filter_["location"] = {"$eq": location}
    if county:
        filter_["county"] = {"$eq": county}
    if language:
        filter_["languages"] = {"$in": [language]}
    return filter_ or None


class DoctorSearch:
    def __init__(
        self,
        settings: Settings,
        embedder: OpenAIEmbedder | None = None,
        timeout: float | None = None,
    ) -> None:
        self._settings = settings
        self._timeout = timeout
        if embedder is None:
            if not settings.openai_api_key:
                raise ValueError("OPENAI_API_KEY is required for search.")
            embedder = OpenAIEmbedder(
                api_key=settings.openai_api_key,
                model=settings.openai_embedding_model,
                batch_size=1,
                timeout=timeout,
            )
        self._embedder = embedder
        if not settings.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY is required for search.")
        client = build_client(settings.pinecone_api_key)
        self._index = get_index(client, settings.pinecone_index_name)

    def search(
        self,
        query: str,
        speciality: str | None = None,
        location: str | None = None,
        county: str | None = None,
        language: str | None = None,
        top_k: int = 5,
    ) -> list[DoctorSearchResult]:
        vector = self._embedder.embed_batch([query])[0]
        filter_ = build_metadata_filter(speciality, location, county, language)
        kwargs = {}
        if getattr(self, "_timeout", None) is not None:
            kwargs["timeout"] = self._timeout
        response = self._index.query(
            vector=vector,
            top_k=top_k,
            namespace=self._settings.pinecone_namespace,
            filter=filter_,
            include_metadata=True,
            **kwargs,
        )
        results = []
        for match in response.matches:
            if match.metadata is None:
                raise ValueError("Search result is missing metadata.")
            results.append(DoctorSearchResult.model_validate({**match.metadata, "score": match.score}))
        return results
