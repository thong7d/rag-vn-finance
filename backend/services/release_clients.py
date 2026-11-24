"""Provider clients whose non-secret behavior comes only from a captured release."""
from dataclasses import dataclass, field

import cohere
from pydantic import SecretStr

from rag_release.manifest import RerankerSpec


@dataclass(frozen=True)
class CohereReranker:
    api_key: SecretStr = field(repr=False)

    def __post_init__(self):
        if not self.api_key.get_secret_value():
            raise ValueError("A reranker credential is required")

    def __call__(self, question: str, texts: list[str], *, spec: RerankerSpec,
                 top_n: int) -> list[tuple[int, float]]:
        with cohere.Client(api_key=self.api_key.get_secret_value(),
                           timeout=spec.timeout_seconds) as client:
            response = client.rerank(
                model=spec.model, query=question, documents=texts, top_n=top_n,
                request_options={"max_retries": 0},
            )
        return [(item.index, item.relevance_score) for item in response.results]
