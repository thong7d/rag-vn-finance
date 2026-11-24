"""Track synchronous work across request cancellation without releasing capacity early."""
import asyncio


class WorkTracker:
    def __init__(self):
        self._tasks = set()

    @property
    def pending(self) -> bool:
        return bool(self._tasks)

    async def call(self, function, *args):
        task = asyncio.create_task(asyncio.to_thread(function, *args))
        self._tasks.add(task)

        def completed(future):
            self._tasks.discard(future)
            if not future.cancelled():
                future.exception()  # Retrieve exceptions even after the caller disconnects.

        task.add_done_callback(completed)
        return await asyncio.shield(task)

    async def wait(self):
        cancelled = None
        while self._tasks:
            pending = asyncio.gather(*tuple(self._tasks), return_exceptions=True)
            while not pending.done():
                try:
                    await asyncio.shield(pending)
                except asyncio.CancelledError as exc:
                    # Retain this drain until its real threads finish. Cancelling
                    # an asyncio wrapper cannot stop a synchronous SDK operation.
                    cancelled = exc
        if cancelled is not None:
            raise cancelled
