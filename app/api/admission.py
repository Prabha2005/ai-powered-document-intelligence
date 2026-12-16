"""Process-local admission control for prescription pipeline requests."""

from __future__ import annotations

import math
import os
import re
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass

import anyio
from anyio import WouldBlock

MAX_CONCURRENCY_ENV = "PRESCRIPTION_PIPELINE_MAX_CONCURRENCY"
MAX_WAITING_ENV = "PRESCRIPTION_PIPELINE_MAX_WAITING"
WAIT_TIMEOUT_ENV = "PRESCRIPTION_PIPELINE_WAIT_TIMEOUT_SECONDS"

_POSITIVE_FLOAT_PATTERN = re.compile(
    r"[+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)


class PipelineAdmissionConfigurationError(ValueError):
    """Raised when pipeline admission environment settings are invalid."""


class PipelineAdmissionWaitTimeout(Exception):
    """Raised when a request cannot acquire an active pipeline slot in time."""


@dataclass(frozen=True)
class PipelineAdmissionSettings:
    max_concurrency: int
    max_waiting: int
    wait_timeout_seconds: float | None

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_concurrency, bool)
            or not isinstance(self.max_concurrency, int)
            or self.max_concurrency <= 0
        ):
            raise PipelineAdmissionConfigurationError(
                f"{MAX_CONCURRENCY_ENV} must be a positive integer."
            )
        if (
            isinstance(self.max_waiting, bool)
            or not isinstance(self.max_waiting, int)
            or self.max_waiting < 0
        ):
            raise PipelineAdmissionConfigurationError(
                f"{MAX_WAITING_ENV} must be a nonnegative integer."
            )
        if self.wait_timeout_seconds is not None and (
            isinstance(self.wait_timeout_seconds, bool)
            or not isinstance(self.wait_timeout_seconds, (int, float))
            or not math.isfinite(self.wait_timeout_seconds)
            or self.wait_timeout_seconds <= 0
        ):
            raise PipelineAdmissionConfigurationError(
                f"{WAIT_TIMEOUT_ENV} must be a finite positive number."
            )
        if self.max_waiting > 0 and self.wait_timeout_seconds is None:
            raise PipelineAdmissionConfigurationError(
                f"{WAIT_TIMEOUT_ENV} is required when {MAX_WAITING_ENV} is "
                "greater than zero."
            )


def _parse_integer(name: str, raw_value: str, *, minimum: int) -> int:
    value = raw_value.strip()
    requirement = "positive" if minimum == 1 else "nonnegative"
    if not re.fullmatch(r"[0-9]+", value):
        raise PipelineAdmissionConfigurationError(
            f"{name} must be a {requirement} integer."
        )

    try:
        parsed = int(value)
    except ValueError as error:
        raise PipelineAdmissionConfigurationError(
            f"{name} must be a {requirement} integer."
        ) from error
    if parsed < minimum:
        raise PipelineAdmissionConfigurationError(
            f"{name} must be a {requirement} integer."
        )
    return parsed


def load_pipeline_admission_settings(
    environ: Mapping[str, str] | None = None,
) -> PipelineAdmissionSettings | None:
    """Load optional process-local admission settings from environment values."""
    values = os.environ if environ is None else environ
    active_raw = values.get(MAX_CONCURRENCY_ENV)
    waiting_is_set = MAX_WAITING_ENV in values
    timeout_is_set = WAIT_TIMEOUT_ENV in values

    if active_raw is None:
        if waiting_is_set or timeout_is_set:
            raise PipelineAdmissionConfigurationError(
                f"{MAX_CONCURRENCY_ENV} must be set when "
                f"{MAX_WAITING_ENV} or {WAIT_TIMEOUT_ENV} is configured."
            )
        return None

    max_concurrency = _parse_integer(
        MAX_CONCURRENCY_ENV,
        active_raw,
        minimum=1,
    )
    max_waiting = (
        _parse_integer(
            MAX_WAITING_ENV,
            values[MAX_WAITING_ENV],
            minimum=0,
        )
        if waiting_is_set
        else 0
    )

    wait_timeout_seconds: float | None = None
    if timeout_is_set:
        raw_timeout = values[WAIT_TIMEOUT_ENV].strip()
        if not _POSITIVE_FLOAT_PATTERN.fullmatch(raw_timeout):
            raise PipelineAdmissionConfigurationError(
                f"{WAIT_TIMEOUT_ENV} must be a finite positive number."
            )
        try:
            wait_timeout_seconds = float(raw_timeout)
        except ValueError as error:
            raise PipelineAdmissionConfigurationError(
                f"{WAIT_TIMEOUT_ENV} must be a finite positive number."
            ) from error
        if not math.isfinite(wait_timeout_seconds) or wait_timeout_seconds <= 0:
            raise PipelineAdmissionConfigurationError(
                f"{WAIT_TIMEOUT_ENV} must be a finite positive number."
            )

    return PipelineAdmissionSettings(
        max_concurrency=max_concurrency,
        max_waiting=max_waiting,
        wait_timeout_seconds=wait_timeout_seconds,
    )


class PipelineAdmission:
    """Bound admitted requests and active pipeline executions in one process."""

    def __init__(self, settings: PipelineAdmissionSettings) -> None:
        self.settings = settings
        self._reservations = anyio.CapacityLimiter(
            settings.max_concurrency + settings.max_waiting
        )
        self._active_slots = anyio.Semaphore(settings.max_concurrency)

    @classmethod
    def from_environment(cls) -> PipelineAdmission | None:
        settings = load_pipeline_admission_settings()
        return cls(settings) if settings is not None else None

    def try_reserve(self) -> bool:
        """Reserve one in-flight request without waiting for capacity."""
        try:
            self._reservations.acquire_nowait()
        except WouldBlock:
            return False
        return True

    def release_reservation(self) -> None:
        """Release one request reservation held by the current task."""
        self._reservations.release()

    @asynccontextmanager
    async def active_slot(self) -> AsyncIterator[None]:
        """Acquire an active slot, optionally timing out while waiting."""
        acquired = False
        try:
            try:
                self._active_slots.acquire_nowait()
            except WouldBlock:
                if self.settings.wait_timeout_seconds is None:
                    await self._active_slots.acquire()
                else:
                    try:
                        with anyio.fail_after(
                            self.settings.wait_timeout_seconds
                        ):
                            await self._active_slots.acquire()
                    except TimeoutError as error:
                        raise PipelineAdmissionWaitTimeout from error
            acquired = True
            yield
        finally:
            if acquired:
                self._active_slots.release()
