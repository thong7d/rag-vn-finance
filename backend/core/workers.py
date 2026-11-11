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
        while self._tasks:
            await asyncio.gather(*tuple(self._tasks), return_exceptions=True)
