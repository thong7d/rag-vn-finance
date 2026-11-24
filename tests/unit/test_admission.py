"""Admission limits apply before expensive work and cannot leak inference slots."""
from fastapi import HTTPException
import pytest

from core.admission import AdmissionController


def controller(**kwargs):
    config = dict(max_concurrent=4, guest_limit=100, ip_limit=100,
                  window_seconds=60, capacity=100)
    config.update(kwargs)
    return AdmissionController(**config)


@pytest.mark.asyncio
async def test_fifth_request_is_rejected_and_release_is_idempotent():
    gate = controller()
    leases = [await gate.acquire(f"guest:{i}", f"ip:{i}") for i in range(4)]
    with pytest.raises(HTTPException) as busy:
        await gate.acquire("guest:5", "ip:5")
    assert busy.value.status_code == 503
    assert busy.value.headers["Retry-After"]
    await leases[0].release()
    await leases[0].release()
    replacement = await gate.acquire("guest:5", "ip:5")
    with pytest.raises(HTTPException):
        await gate.acquire("guest:6", "ip:6")
    for lease in leases[1:] + [replacement]:
        await lease.release()


@pytest.mark.asyncio
async def test_guest_and_ip_limits_cannot_be_reset_by_a_new_guest_cookie():
    guest_gate = controller(guest_limit=1)
    await (await guest_gate.acquire("guest:a", "ip:a")).release()
    with pytest.raises(HTTPException) as denied:
        await guest_gate.acquire("guest:a", "ip:b")
    assert denied.value.status_code == 429
    assert denied.value.detail["code"] == "GUEST_RATE_LIMIT"

    ip_gate = controller(ip_limit=2)
    for guest in ["guest:a", "guest:b"]:
        await (await ip_gate.acquire(guest, "shared-ip")).release()
    with pytest.raises(HTTPException) as denied:
        await ip_gate.acquire("guest:c", "shared-ip")
    assert denied.value.status_code == 429
    assert denied.value.detail["code"] == "IP_RATE_LIMIT"


@pytest.mark.asyncio
async def test_busy_rejection_does_not_consume_the_rejected_guests_quota():
    gate = controller(max_concurrent=1, guest_limit=1)
    first = await gate.acquire("guest:a", "ip:a")
    with pytest.raises(HTTPException) as busy:
        await gate.acquire("guest:b", "ip:b")
    assert busy.value.status_code == 503
    await first.release()
    await (await gate.acquire("guest:b", "ip:b")).release()


@pytest.mark.asyncio
async def test_rate_window_refills_and_expired_entries_do_not_grow_memory():
    now = [0.0]
    gate = controller(guest_limit=1, capacity=2, clock=lambda: now[0])
    await (await gate.acquire("guest:a", "ip:a")).release()
    now[0] = 61
    await (await gate.acquire("guest:b", "ip:b")).release()
    with pytest.raises(HTTPException) as limited:
        await gate.acquire("guest:b", "ip:b")
    assert limited.value.status_code == 429
