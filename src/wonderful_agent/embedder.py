import logging

from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class OpenAIEmbedder:
    def __init__(
        self, api_key: str, model: str, batch_size: int, timeout: float | None = None
    ) -> None:
        if timeout is None:
            self._client = OpenAI(api_key=api_key)
        else:
            self._client = OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
        self._model = model
        self._batch_size = batch_size
        self.dimension: int | None = None

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embeds all `texts`, chunked into `batch_size`-sized API calls.
        Order of the returned vectors matches the order of `texts`."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            chunk = texts[start : start + self._batch_size]
            vectors.extend(self._embed_chunk(chunk))
        return vectors

    @retry(
        retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _embed_chunk(self, chunk: list[str]) -> list[list[float]]:
        logger.debug("Embedding %d texts via %s", len(chunk), self._model)
        response = self._client.embeddings.create(model=self._model, input=chunk)
        if self.dimension is None:
            self.dimension = len(response.data[0].embedding)
        return [item.embedding for item in response.data]
