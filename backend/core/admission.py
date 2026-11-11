"""Bounded admission for one API process; persistent spend reservations live in DB."""
import asyncio
import time
from collections import deque

from fastapi import HTTPException


def _denied(status: int, code: str, message: str, retry: int = 5):
    return HTTPException(status, detail={"code": code, "message": message},
                         headers={"Retry-After": str(max(1, retry))})


class AdmissionLease:
    def __init__(self, gate):
        self._gate = gate
        self._released = False

    async def release(self):
        async with self._gate._lock:
            if not self._released:
                self._released = True
                self._gate._active -= 1


class AdmissionController:
    def __init__(self, *, max_concurrent=4, guest_limit=8, ip_limit=20,
                 window_seconds=60, capacity=10000, clock=time.monotonic):
        if min(max_concurrent, guest_limit, ip_limit, window_seconds, capacity) <= 0:
            raise ValueError("Admission limits must be positive")
        self._max_concurrent = max_concurrent
        self._limits = {"guest": guest_limit, "ip": ip_limit}
        self._window = window_seconds
        self._capacity = capacity
        self._clock = clock
        self._lock = asyncio.Lock()
        self._active = 0
        self._requests = {}
        self._next_prune = 0.0

    async def acquire(self, guest: str, ip: str) -> AdmissionLease:
        async with self._lock:
            if self._active >= self._max_concurrent:
                raise _denied(503, "INFERENCE_BUSY", "All inference slots are busy.")
            now = self._clock()
            cutoff = now - self._window
            keys = [("guest", guest), ("ip", ip)]
            if now >= self._next_prune or len(self._requests) >= self._capacity:
                for key in list(self._requests):
                    values = self._requests[key]
                    while values and values[0] <= cutoff:
                        values.popleft()
                    if not values:
                        del self._requests[key]
                self._next_prune = now + self._window
            for kind, value in keys:
                values = self._requests.get((kind, value), ())
                while values and values[0] <= cutoff:
                    values.popleft()
                if len(values) >= self._limits[kind]:
                    raise _denied(429, kind.upper() + "_RATE_LIMIT",
                                  "Request rate exceeded.", int(values[0] + self._window - now) + 1)
            new_keys = sum(key not in self._requests for key in keys)
            if len(self._requests) + new_keys > self._capacity:
                raise _denied(503, "ADMISSION_CAPACITY", "Admission capacity is temporarily full.")
            for key in keys:
                self._requests.setdefault(key, deque()).append(now)
            self._active += 1
            return AdmissionLease(self)
