"""A response owns its async iterator even if the transport disconnects at yield."""
import anyio
from starlette.responses import StreamingResponse


class OwnedStreamingResponse(StreamingResponse):
    def __init__(self, content, *, finalize, **kwargs):
        super().__init__(content, **kwargs)
        self._finalize = finalize

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    with anyio.move_on_after(5):
                        await self.body_iterator.aclose()
                finally:
                    await self._finalize()
