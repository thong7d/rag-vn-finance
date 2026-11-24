"""One immutable request resource combines verified retrieval and captured model plans.

The startup owner retains and closes SDK clients after request workers drain. This value
does not create clients, publish readiness, change an app pointer or own shutdown itself.
"""
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from rag_release.encoder_gateway import VerifiedQueryEncoder
from rag_release.manifest import ReleaseManifest
from rag_release.model_plan import ReleaseModelPlan
from rag_release.serving_retrieval import ReleaseRetriever, RetrievalResult, Source
from services.decomposer import decompose_query
from services.generation import stream_answer


@dataclass(frozen=True)
class ReleaseRuntime:
    retrieval: ReleaseRetriever
    models: ReleaseModelPlan

    def __post_init__(self):
        if (not isinstance(self.retrieval, ReleaseRetriever)
                or not isinstance(self.models, ReleaseModelPlan)
                or self.retrieval.manifest != self.models.manifest):
            raise ValueError("Runtime resources belong to different releases")
        encoder = self.retrieval.encode_query
        if (not isinstance(encoder, VerifiedQueryEncoder)
                or encoder.manifest != self.models.manifest):
            raise ValueError("Runtime needs a verified query encoder for its release")

    @property
    def manifest(self) -> ReleaseManifest:
        return self.models.manifest

    @property
    def release_id(self) -> str:
        return self.manifest.release_id

    def token_reservation(self, *, decompose: bool) -> int:
        return self.models.token_reservation(decompose=decompose)

    def decompose_query(self, question: str) -> list[str]:
        return decompose_query(question, plan=self.models.decomposition)

    async def retrieve(self, question: str, queries: list[str], *, run_sync: Callable) -> RetrievalResult:
        return await self.retrieval.retrieve(question, queries, run_sync=run_sync)

    def stream_answer(self, question: str, sources: tuple[Source, ...], *,
                      message_id: str) -> AsyncIterator[str]:
        if (type(sources) is not tuple or not sources or len(sources) > self.manifest.retrieval.final_k
                or any(not isinstance(source, Source) or source.release_id != self.release_id
                       for source in sources)):
            raise ValueError("Generation needs usable sources from the captured release")
        # Return the owned engine iterator directly: its caller must close it, including
        # cancellation/disconnect. An extra async-for wrapper would need its own aclosing.
        return stream_answer(
            question, [source.model_dump(mode="json") for source in sources],
            message_id=message_id, plan=self.models.generation,
        )
