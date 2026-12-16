"""Unit tests for process-local pipeline admission controls."""

import asyncio

import pytest

from app.api.admission import (
    MAX_CONCURRENCY_ENV,
    MAX_WAITING_ENV,
    WAIT_TIMEOUT_ENV,
    PipelineAdmission,
    PipelineAdmissionConfigurationError,
    PipelineAdmissionSettings,
    PipelineAdmissionWaitTimeout,
    load_pipeline_admission_settings,
)


def test_admission_settings_are_optional_and_default_waiting_to_zero() -> None:
    assert load_pipeline_admission_settings({}) is None
    settings = load_pipeline_admission_settings({MAX_CONCURRENCY_ENV: "3"})

    assert settings == PipelineAdmissionSettings(
        max_concurrency=3,
        max_waiting=0,
        wait_timeout_seconds=None,
    )


def test_admission_settings_parse_wait_budget_and_timeout() -> None:
    settings = load_pipeline_admission_settings(
        {
            MAX_CONCURRENCY_ENV: "3",
            MAX_WAITING_ENV: "2",
            WAIT_TIMEOUT_ENV: "1.25",
        }
    )

    assert settings == PipelineAdmissionSettings(
        max_concurrency=3,
        max_waiting=2,
        wait_timeout_seconds=1.25,
    )


@pytest.mark.parametrize(
    "values",
    [
        {MAX_WAITING_ENV: "0"},
        {WAIT_TIMEOUT_ENV: "1"},
        {MAX_CONCURRENCY_ENV: ""},
        {MAX_CONCURRENCY_ENV: "0"},
        {MAX_CONCURRENCY_ENV: "-1"},
        {MAX_CONCURRENCY_ENV: "true"},
        {MAX_CONCURRENCY_ENV: "1.5"},
        {MAX_CONCURRENCY_ENV: "9" * 5000},
        {MAX_CONCURRENCY_ENV: "1", MAX_WAITING_ENV: "-1"},
        {MAX_CONCURRENCY_ENV: "1", MAX_WAITING_ENV: "false"},
        {MAX_CONCURRENCY_ENV: "1", MAX_WAITING_ENV: "1"},
        {MAX_CONCURRENCY_ENV: "1", WAIT_TIMEOUT_ENV: ""},
        {MAX_CONCURRENCY_ENV: "1", WAIT_TIMEOUT_ENV: "0"},
        {MAX_CONCURRENCY_ENV: "1", WAIT_TIMEOUT_ENV: "-1"},
        {MAX_CONCURRENCY_ENV: "1", WAIT_TIMEOUT_ENV: "nan"},
        {MAX_CONCURRENCY_ENV: "1", WAIT_TIMEOUT_ENV: "inf"},
        {MAX_CONCURRENCY_ENV: "1", WAIT_TIMEOUT_ENV: "1e309"},
        {MAX_CONCURRENCY_ENV: "1", WAIT_TIMEOUT_ENV: "true"},
    ],
)
def test_invalid_admission_settings_fail_explicitly(
    values: dict[str, str],
) -> None:
    with pytest.raises(PipelineAdmissionConfigurationError):
        load_pipeline_admission_settings(values)


def test_reservations_are_nonblocking_and_bounded_by_active_plus_waiting() -> None:
    admission = PipelineAdmission(
        PipelineAdmissionSettings(
            max_concurrency=2,
            max_waiting=1,
            wait_timeout_seconds=1,
        )
    )

    async def run_reservations() -> None:
        attempted_count = 0
        all_attempted = asyncio.Event()
        release = asyncio.Event()
        results: list[bool] = []

        async def reserve() -> None:
            nonlocal attempted_count
            acquired = admission.try_reserve()
            results.append(acquired)
            attempted_count += 1
            if attempted_count == 4:
                all_attempted.set()
            if not acquired:
                return
            await release.wait()
            admission.release_reservation()

        tasks = [asyncio.create_task(reserve()) for _ in range(4)]
        await all_attempted.wait()
        assert results.count(True) == 3
        assert results.count(False) == 1
        release.set()
        await asyncio.gather(*tasks)

        assert admission.try_reserve()
        admission.release_reservation()

    asyncio.run(run_reservations())


def test_active_executions_are_bounded_and_waiter_progresses_on_release() -> None:
    admission = PipelineAdmission(
        PipelineAdmissionSettings(
            max_concurrency=2,
            max_waiting=1,
            wait_timeout_seconds=1,
        )
    )

    async def run_active_slots() -> None:
        active = 0
        maximum_active = 0
        first_pair_entered = asyncio.Event()
        third_entered = asyncio.Event()
        release_first_pair = asyncio.Event()

        async def execute(index: int) -> None:
            nonlocal active, maximum_active
            async with admission.active_slot():
                active += 1
                maximum_active = max(maximum_active, active)
                if active == 2:
                    first_pair_entered.set()
                if index == 2:
                    third_entered.set()
                await release_first_pair.wait()
                active -= 1

        first = [asyncio.create_task(execute(index)) for index in range(2)]
        await first_pair_entered.wait()
        third = asyncio.create_task(execute(2))
        await asyncio.sleep(0)
        assert not third_entered.is_set()
        assert active == 2

        release_first_pair.set()
        await asyncio.gather(*first, third)
        assert third_entered.is_set()
        assert maximum_active == 2

    asyncio.run(run_active_slots())


def test_active_slot_timeout_releases_capacity() -> None:
    admission = PipelineAdmission(
        PipelineAdmissionSettings(
            max_concurrency=1,
            max_waiting=0,
            wait_timeout_seconds=0.01,
        )
    )

    async def run_timeout() -> None:
        async with admission.active_slot():
            with pytest.raises(PipelineAdmissionWaitTimeout):
                async with admission.active_slot():
                    pytest.fail("A timed-out waiter must not enter the slot.")

        async with admission.active_slot():
            pass

    asyncio.run(run_timeout())


def test_cancelled_active_slot_waiter_does_not_consume_capacity() -> None:
    admission = PipelineAdmission(
        PipelineAdmissionSettings(
            max_concurrency=1,
            max_waiting=1,
            wait_timeout_seconds=1,
        )
    )

    async def run_cancellation() -> None:
        async with admission.active_slot():
            waiter = asyncio.create_task(wait_for_slot())
            await asyncio.sleep(0)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter

        async with admission.active_slot():
            pass

    async def wait_for_slot() -> None:
        async with admission.active_slot():
            pytest.fail("Cancelled waiter must not acquire the slot.")

    asyncio.run(run_cancellation())
