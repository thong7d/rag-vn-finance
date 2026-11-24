"""Bounded Gradio embedding jobs with explicit resource ownership."""
import json
import threading
import time

import numpy as np
from gradio_client import Client

from core.config import get_settings
from core.logging import setup_logger
from core.metrics import rag_embedding_latency_seconds

logger = setup_logger("EmbeddingService")


def _legacy_vector(raw):
    try:
        if isinstance(raw, str):
            if len(raw.encode("utf-8")) > 200_000:
                raise ValueError("Oversized response")
            raw = json.loads(raw)
        if isinstance(raw, dict):
            raw = next((raw[key] for key in ("data", "embedding", "result")
                        if isinstance(raw.get(key), (list, tuple))), None)
        vector = np.asarray(raw, dtype=np.float32)
        if vector.shape == (1, 1024):
            vector = vector[0]
        if vector.shape != (1024,) or not np.isfinite(vector).all():
            raise ValueError("Invalid vector")
        return vector
    except (ValueError, TypeError, RecursionError):
        raise ValueError("Invalid embedding response") from None


class OpenRouterEmbeddingAPI:
    """Compatibility name for the multilingual-e5-large embedding gateway."""

    def __init__(self):
        settings = get_settings()
        self.space_id = settings.hf_embedding_space
        self.hf_token = settings.hf_token or None
        self.timeout = settings.embedding_timeout_seconds
        self._client = None
        self._client_lock = threading.Lock()

    def _get_client(self):
        with self._client_lock:
            if self._client is None:
                self._client = Client(
                    self.space_id, token=self.hf_token, max_workers=4,
                    httpx_kwargs={"timeout": 10}, verbose=False, analytics_enabled=False,
                )
            return self._client

    def close(self):
        with self._client_lock:
            client, self._client = self._client, None
        if client is not None:
            client.close()

    def encode(self, texts, **_kwargs):
        if isinstance(texts, str):
            texts = [texts]
        started = time.perf_counter()
        client = self._get_client()
        vectors = []
        for text in texts:
            prefixed = text if text.startswith(("query: ", "passage: ")) else "query: " + text
            job = client.submit(text=prefixed, api_name="/encode")
            try:
                raw = job.result(timeout=self.timeout)
            except BaseException:
                job.cancel()
                raise
            vectors.append(_legacy_vector(raw))
        rag_embedding_latency_seconds.observe(time.perf_counter() - started)
        return np.asarray(vectors, dtype=np.float32)
