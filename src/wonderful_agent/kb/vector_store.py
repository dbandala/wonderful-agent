import logging

from pinecone import ServerlessSpec

from ..pinecone_client import build_client, get_index

logger = logging.getLogger(__name__)


class PineconeKnowledgeBase:
    def __init__(
        self,
        api_key: str,
        index_name: str,
        namespace: str,
        cloud: str,
        region: str,
        upsert_batch_size: int,
    ) -> None:
        self._pc = build_client(api_key)
        self._index_name = index_name
        self._namespace = namespace
        self._cloud = cloud
        self._region = region
        self._upsert_batch_size = upsert_batch_size
        self._index = None

    def ensure_index(self, dimension: int) -> None:
        """Idempotently creates the serverless index if it doesn't exist yet."""
        if not self._pc.has_index(self._index_name):
            logger.info("Creating Pinecone index %r (dimension=%d)", self._index_name, dimension)
            self._pc.create_index(
                name=self._index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=self._cloud, region=self._region),
            )
        self._index = get_index(self._pc, self._index_name)

    def upsert_batch(self, ids: list[str], vectors: list[list[float]], metadatas: list[dict]) -> None:
        records = [
            {"id": id_, "values": values, "metadata": metadata}
            for id_, values, metadata in zip(ids, vectors, metadatas)
        ]
        self._index.upsert(
            vectors=records,
            namespace=self._namespace,
            batch_size=self._upsert_batch_size,
            show_progress=False,
        )

    def existing_ids(self) -> set[str]:
        ids: set[str] = set()
        for page in self._index.list(namespace=self._namespace):
            ids.update(item.id for item in page.vectors)
        return ids

    def reconcile_deletions(self, current_ids: set[str]) -> int:
        """Deletes vectors for records no longer present in the current run,
        so removed doctors don't linger as stale ground truth."""
        stale_ids = self.existing_ids() - current_ids
        if stale_ids:
            logger.info("Deleting %d stale vector(s)", len(stale_ids))
            self._index.delete(ids=list(stale_ids), namespace=self._namespace)
        return len(stale_ids)
