"""Measure bounded local concurrency against the running prescription API."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any

import httpx
import cv2
import numpy as np

DEFAULT_LEVELS = (1, 2, 4, 8)
DEFAULT_REQUESTS_PER_LEVEL = 20
MAX_REQUESTS_PER_LEVEL = 20
API_PATH = "/api/v1/prescriptions/extract"
UPLOAD_FIELD = "file"
SAMPLE_INTERVAL_SECONDS = 0.05
OVERALL_REQUEST_TIMEOUT_SECONDS = 50.0
HTTP_TIMEOUT = httpx.Timeout(
    connect=5.0,
    read=45.0,
    write=15.0,
    pool=5.0,
)
MAX_RECORDED_MONITORING_ERRORS = 100


class HarnessError(RuntimeError):
    """Raised when the harness cannot safely perform the requested measurement."""


class WindowsMonitorError(RuntimeError):
    """Raised when a Windows process or memory snapshot cannot be read."""


class ProcessVanishedError(WindowsMonitorError):
    """Raised when a process exits between enumeration and memory sampling."""


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


@dataclass(frozen=True)
class RequestOutcome:
    latency_seconds: float
    status_code: int | None
    transport_exception: str | None


def create_synthetic_prescription_png() -> bytes:
    """Create the fixed, fictitious prescription image used by each request."""
    image = np.full((900, 1600, 3), 255, dtype=np.uint8)
    lines = (
        ("PATIENT NAME: JOHN DOE", 280),
        ("MEDICATION: PARACETAMOL", 460),
        ("DOSAGE: 500 MG", 640),
    )
    for text, baseline in lines:
        cv2.putText(
            image,
            text,
            (100, baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.0,
            (0, 0, 0),
            4,
            lineType=cv2.LINE_AA,
        )

    encoded, image_buffer = cv2.imencode(".png", image)
    if not encoded:
        raise HarnessError("OpenCV could not encode the synthetic PNG.")
    return image_buffer.tobytes()


class WindowsProcessMonitor:
    """Sample an API process tree using Windows Toolhelp and PSAPI calls."""

    TH32CS_SNAPPROCESS = 0x00000002
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    PROCESS_QUERY_INFORMATION = 0x0400
    PROCESS_VM_READ = 0x0010
    ERROR_INVALID_PARAMETER = 87
    ERROR_NO_MORE_FILES = 18

    def __init__(self, api_pid: int) -> None:
        if os.name != "nt":
            raise HarnessError("Windows process monitoring requires Windows.")
        if api_pid <= 0:
            raise HarnessError("The API PID must be a positive integer.")

        self.api_pid = api_pid
        self.sample_interval_seconds = SAMPLE_INTERVAL_SECONDS
        self._stop_event = Event()
        self._lock = Lock()
        self._thread: Thread | None = None
        self._sample_count = 0
        self._peak_tesseract_count: int | None = None
        self._peak_api_working_set: int | None = None
        self._peak_child_working_set: int | None = None
        self._incomplete_child_memory_samples = 0
        self._monitoring_errors: Counter[str] = Counter()
        self._suppressed_monitoring_errors = 0

        try:
            self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            self._psapi = ctypes.WinDLL("psapi", use_last_error=True)
        except OSError as error:
            raise HarnessError(
                f"Could not load Windows process-monitoring APIs "
                f"({type(error).__name__})."
            ) from error
        self._configure_windows_apis()

    def _configure_windows_apis(self) -> None:
        self._kernel32.CreateToolhelp32Snapshot.argtypes = [
            wintypes.DWORD,
            wintypes.DWORD,
        ]
        self._kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        self._kernel32.Process32FirstW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESSENTRY32W),
        ]
        self._kernel32.Process32FirstW.restype = wintypes.BOOL
        self._kernel32.Process32NextW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESSENTRY32W),
        ]
        self._kernel32.Process32NextW.restype = wintypes.BOOL
        self._kernel32.OpenProcess.argtypes = [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        self._kernel32.OpenProcess.restype = wintypes.HANDLE
        self._kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._kernel32.CloseHandle.restype = wintypes.BOOL
        self._psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
            wintypes.DWORD,
        ]
        self._psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    def _process_snapshot(self) -> dict[int, tuple[int, str]]:
        snapshot = self._kernel32.CreateToolhelp32Snapshot(
            self.TH32CS_SNAPPROCESS, 0
        )
        if not snapshot or snapshot == self.INVALID_HANDLE_VALUE:
            error_code = ctypes.get_last_error()
            raise WindowsMonitorError(
                f"CreateToolhelp32Snapshot failed (WinError {error_code})."
            )

        processes: dict[int, tuple[int, str]] = {}
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        try:
            if not self._kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
                error_code = ctypes.get_last_error()
                raise WindowsMonitorError(
                    f"Process32FirstW failed (WinError {error_code})."
                )

            while True:
                processes[int(entry.th32ProcessID)] = (
                    int(entry.th32ParentProcessID),
                    entry.szExeFile,
                )
                if self._kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                    continue
                error_code = ctypes.get_last_error()
                if error_code != self.ERROR_NO_MORE_FILES:
                    raise WindowsMonitorError(
                        f"Process32NextW failed (WinError {error_code})."
                    )
                break
        finally:
            self._kernel32.CloseHandle(snapshot)

        return processes

    def verify_api_pid(self) -> None:
        processes = self._process_snapshot()
        if self.api_pid not in processes:
            raise HarnessError(
                f"API PID {self.api_pid} is not present in the Windows process list."
            )

    @staticmethod
    def _descendants(
        processes: dict[int, tuple[int, str]], root_pid: int
    ) -> set[int]:
        child_map: dict[int, list[int]] = defaultdict(list)
        for pid, (parent_pid, _) in processes.items():
            child_map[parent_pid].append(pid)

        descendants: set[int] = set()
        pending = [root_pid]
        while pending:
            parent_pid = pending.pop()
            for child_pid in child_map.get(parent_pid, []):
                if child_pid not in descendants:
                    descendants.add(child_pid)
                    pending.append(child_pid)
        return descendants

    def _working_set_bytes(self, pid: int) -> int:
        access = self.PROCESS_QUERY_INFORMATION | self.PROCESS_VM_READ
        process_handle = self._kernel32.OpenProcess(access, False, pid)
        if not process_handle:
            error_code = ctypes.get_last_error()
            if error_code == self.ERROR_INVALID_PARAMETER:
                raise ProcessVanishedError(f"PID {pid} exited during sampling.")
            raise WindowsMonitorError(
                f"OpenProcess failed for PID {pid} (WinError {error_code})."
            )

        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
        try:
            success = self._psapi.GetProcessMemoryInfo(
                process_handle,
                ctypes.byref(counters),
                counters.cb,
            )
            if not success:
                error_code = ctypes.get_last_error()
                raise WindowsMonitorError(
                    f"GetProcessMemoryInfo failed for PID {pid} "
                    f"(WinError {error_code})."
                )
            return int(counters.WorkingSetSize)
        finally:
            self._kernel32.CloseHandle(process_handle)

    def _record_error(self, message: str) -> None:
        with self._lock:
            if (
                message not in self._monitoring_errors
                and len(self._monitoring_errors) >= MAX_RECORDED_MONITORING_ERRORS
            ):
                self._suppressed_monitoring_errors += 1
                return
            self._monitoring_errors[message] += 1

    def _record_snapshot(self, processes: dict[int, tuple[int, str]]) -> None:
        if self.api_pid not in processes:
            self._record_error(
                f"API PID {self.api_pid} was absent from a process snapshot."
            )
            return

        descendants = self._descendants(processes, self.api_pid)
        tesseract_count = sum(
            1
            for pid in descendants
            if processes[pid][1].lower() == "tesseract.exe"
        )
        with self._lock:
            self._sample_count += 1
            if (
                self._peak_tesseract_count is None
                or tesseract_count > self._peak_tesseract_count
            ):
                self._peak_tesseract_count = tesseract_count

        try:
            api_working_set = self._working_set_bytes(self.api_pid)
            with self._lock:
                if (
                    self._peak_api_working_set is None
                    or api_working_set > self._peak_api_working_set
                ):
                    self._peak_api_working_set = api_working_set
        except ProcessVanishedError:
            self._record_error(
                f"API PID {self.api_pid} exited during a working-set sample."
            )
        except WindowsMonitorError as error:
            self._record_error(str(error))

        child_working_set = 0
        child_memory_complete = True
        for child_pid in descendants:
            try:
                child_working_set += self._working_set_bytes(child_pid)
            except ProcessVanishedError:
                child_memory_complete = False
            except WindowsMonitorError as error:
                child_memory_complete = False
                self._record_error(str(error))

        if child_memory_complete:
            with self._lock:
                if (
                    self._peak_child_working_set is None
                    or child_working_set > self._peak_child_working_set
                ):
                    self._peak_child_working_set = child_working_set
        else:
            with self._lock:
                self._incomplete_child_memory_samples += 1

    def _sample_once(self) -> None:
        try:
            processes = self._process_snapshot()
            self._record_snapshot(processes)
        except Exception as error:
            self._record_error(
                f"Process sample failed ({type(error).__name__})."
            )

    def _sample_loop(self) -> None:
        while not self._stop_event.is_set():
            self._sample_once()
            self._stop_event.wait(self.sample_interval_seconds)

    def start(self) -> None:
        if self._thread is not None:
            raise HarnessError("This process monitor has already been started.")
        self.verify_api_pid()
        self._sample_once()
        self._thread = Thread(
            target=self._sample_loop,
            name=f"api-process-monitor-{self.api_pid}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()

    def report(self) -> dict[str, Any]:
        with self._lock:
            errors = [
                {"error": message, "occurrences": count}
                for message, count in sorted(self._monitoring_errors.items())
            ]
            return {
                "sampling_interval_seconds": self.sample_interval_seconds,
                "successful_process_snapshot_samples": self._sample_count,
                "sampled_peak_concurrent_tesseract_descendants": (
                    self._peak_tesseract_count
                ),
                "sampled_peak_api_process_working_set_bytes": (
                    self._peak_api_working_set
                ),
                "sampled_peak_aggregate_child_process_working_set_bytes": (
                    self._peak_child_working_set
                ),
                "incomplete_child_memory_samples": (
                    self._incomplete_child_memory_samples
                ),
                "incomplete_child_memory_note": (
                    "A sample is incomplete when a descendant exits during "
                    "working-set reads."
                ),
                "working_set_note": (
                    "Sampled estimates; summed process working sets are not exact "
                    "physical memory usage."
                ),
                "monitoring_errors": errors,
                "suppressed_monitoring_error_kinds": (
                    self._suppressed_monitoring_errors
                ),
            }


def inspect_temporary_root(root: Path) -> dict[str, Any]:
    if not root.exists():
        return {
            "is_empty": None,
            "leftover_paths": [],
            "unexpected_entries": [],
            "inspection_errors": [f"Temporary root does not exist: {root}"],
        }
    if not root.is_dir():
        return {
            "is_empty": None,
            "leftover_paths": [],
            "unexpected_entries": [],
            "inspection_errors": [f"Temporary root is not a directory: {root}"],
        }

    leftovers: list[str] = []
    unexpected_entries: list[str] = []
    errors: list[str] = []

    def record_inspection_error(error: OSError) -> None:
        errors.append(
            f"Could not inspect {error.filename or root} "
            f"({type(error).__name__})."
        )

    application_prefixes = ("prescription-api-", "prescription-ocr-")
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                entry_path = str(Path(entry.path))
                if not entry.name.startswith(application_prefixes):
                    unexpected_entries.append(entry_path)
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        leftovers.append(entry_path)
                    else:
                        unexpected_entries.append(entry_path)
                except OSError as error:
                    record_inspection_error(error)
    except OSError as error:
        record_inspection_error(error)

    return {
        "is_empty": not leftovers if not errors else None,
        "leftover_paths": sorted(leftovers),
        "unexpected_entries": sorted(unexpected_entries),
        "inspection_errors": errors,
    }


def ensure_temp_root_is_empty(root: Path) -> None:
    result = inspect_temporary_root(root)
    if result["is_empty"] is not True:
        details = result["leftover_paths"] or result["inspection_errors"]
        raise HarnessError(
            "The dedicated API temporary directory must exist and be empty "
            f"before measurement. Inspect: {details}"
        )


async def post_synthetic_image(
    client: httpx.AsyncClient, image_bytes: bytes
) -> httpx.Response:
    async with asyncio.timeout(OVERALL_REQUEST_TIMEOUT_SECONDS):
        return await client.post(
            API_PATH,
            files={
                UPLOAD_FIELD: (
                    "synthetic-prescription.png",
                    image_bytes,
                    "image/png",
                )
            },
        )


async def send_one_request(
    client: httpx.AsyncClient,
    image_bytes: bytes,
    semaphore: asyncio.Semaphore,
) -> RequestOutcome:
    started = time.perf_counter()
    async with semaphore:
        try:
            response = await post_synthetic_image(client, image_bytes)
        except TimeoutError:
            return RequestOutcome(
                latency_seconds=time.perf_counter() - started,
                status_code=None,
                transport_exception="OverallRequestTimeout",
            )
        except httpx.RequestError as error:
            return RequestOutcome(
                latency_seconds=time.perf_counter() - started,
                status_code=None,
                transport_exception=type(error).__name__,
            )
        return RequestOutcome(
            latency_seconds=time.perf_counter() - started,
            status_code=response.status_code,
            transport_exception=None,
        )


async def run_batch(
    client: httpx.AsyncClient,
    image_bytes: bytes,
    concurrency: int,
    request_count: int,
) -> tuple[list[RequestOutcome], float]:
    semaphore = asyncio.Semaphore(concurrency)
    batch_started = time.perf_counter()
    tasks = [
        asyncio.create_task(send_one_request(client, image_bytes, semaphore))
        for _ in range(request_count)
    ]
    try:
        outcomes = await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return outcomes, time.perf_counter() - batch_started


def latency_summary(outcomes: list[RequestOutcome]) -> dict[str, float | None]:
    if not outcomes:
        return {
            "minimum_seconds": None,
            "median_seconds": None,
            "nearest_rank_p95_seconds": None,
            "maximum_seconds": None,
        }
    latencies = sorted(outcome.latency_seconds for outcome in outcomes)
    p95_index = max(0, (95 * len(latencies) + 99) // 100 - 1)
    return {
        "minimum_seconds": latencies[0],
        "median_seconds": (
            latencies[(len(latencies) - 1) // 2] + latencies[len(latencies) // 2]
        )
        / 2,
        "nearest_rank_p95_seconds": latencies[p95_index],
        "maximum_seconds": latencies[-1],
    }


def summarize_batch(
    concurrency: int,
    request_count: int,
    outcomes: list[RequestOutcome],
    elapsed_seconds: float,
    monitor_report: dict[str, Any],
    cleanup_report: dict[str, Any],
) -> dict[str, Any]:
    status_codes = Counter(
        outcome.status_code
        for outcome in outcomes
        if outcome.status_code is not None
    )
    transport_exceptions = Counter(
        outcome.transport_exception
        for outcome in outcomes
        if outcome.transport_exception is not None
    )
    successful = sum(
        1
        for outcome in outcomes
        if outcome.status_code is not None and 200 <= outcome.status_code < 300
    )
    failed = request_count - successful

    return {
        "concurrency_level": concurrency,
        "total_requests": request_count,
        "successful_requests": successful,
        "failed_requests": failed,
        "status_code_distribution": {
            str(status): count for status, count in sorted(status_codes.items())
        },
        "transport_exceptions": {
            "count": sum(transport_exceptions.values()),
            "by_exception_type": dict(sorted(transport_exceptions.items())),
        },
        "latency_seconds": latency_summary(outcomes),
        "batch_elapsed_seconds": elapsed_seconds,
        "successful_requests_per_second": (
            successful / elapsed_seconds if elapsed_seconds > 0 else None
        ),
        "total_requests_per_second": (
            request_count / elapsed_seconds if elapsed_seconds > 0 else None
        ),
        "503_count": status_codes.get(503, 0),
        "confirmed_tesseract_timeout_count": (
            "not observable through the current API contract"
        ),
        "process_monitoring": monitor_report,
        "temporary_directory_cleanup": cleanup_report,
    }


def create_client(port: int) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{port}",
        timeout=HTTP_TIMEOUT,
        limits=httpx.Limits(
            max_connections=max(DEFAULT_LEVELS),
            max_keepalive_connections=max(DEFAULT_LEVELS),
        ),
        trust_env=False,
    )


async def run_measurements(args: argparse.Namespace) -> dict[str, Any]:
    temp_root: Path = args.temp_root.resolve()
    ensure_temp_root_is_empty(temp_root)

    try:
        monitor_probe = WindowsProcessMonitor(args.api_pid)
        monitor_probe.verify_api_pid()
    except WindowsMonitorError as error:
        raise HarnessError(
            f"Could not inspect API PID {args.api_pid}: {error}"
        ) from error

    image_bytes = create_synthetic_prescription_png()
    if not image_bytes:
        raise HarnessError("The synthetic PNG image generator produced an empty file.")
    image_sha256 = hashlib.sha256(image_bytes).hexdigest()

    client = create_client(args.port)
    async with client:
        try:
            health_response = await client.get("/health")
        except httpx.RequestError as error:
            raise HarnessError(
                "The local API health endpoint is unavailable "
                f"({type(error).__name__})."
            ) from error
        if health_response.status_code != 200:
            raise HarnessError(
                "The local API health endpoint returned "
                f"HTTP {health_response.status_code}."
            )

        try:
            warmup_response = await post_synthetic_image(client, image_bytes)
        except (httpx.RequestError, TimeoutError) as error:
            raise HarnessError(
                f"The excluded warm-up request failed ({type(error).__name__})."
            ) from error
        if warmup_response.status_code != 200:
            raise HarnessError(
                "The excluded warm-up request returned "
                f"HTTP {warmup_response.status_code}; no measurements were run."
            )

        warmup_cleanup = inspect_temporary_root(temp_root)
        if warmup_cleanup["is_empty"] is not True:
            details = (
                warmup_cleanup["leftover_paths"]
                or warmup_cleanup["inspection_errors"]
            )
            raise HarnessError(
                "The API temporary directory was not empty after warm-up. "
                f"Inspect: {details}"
            )

        level_results: list[dict[str, Any]] = []
        for concurrency in args.levels:
            monitor = WindowsProcessMonitor(args.api_pid)
            try:
                monitor.start()
            except (HarnessError, WindowsMonitorError) as error:
                raise HarnessError(
                    f"Could not start monitoring API PID {args.api_pid}: {error}"
                ) from error

            try:
                outcomes, elapsed_seconds = await run_batch(
                    client,
                    image_bytes,
                    concurrency,
                    args.requests_per_level,
                )
            finally:
                monitor.stop()

            cleanup_report = inspect_temporary_root(temp_root)
            level_results.append(
                summarize_batch(
                    concurrency,
                    args.requests_per_level,
                    outcomes,
                    elapsed_seconds,
                    monitor.report(),
                    cleanup_report,
                )
            )

    return {
        "measurement_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "api_base_url": f"http://127.0.0.1:{args.port}",
        "api_port": args.port,
        "endpoint": API_PATH,
        "multipart_field": UPLOAD_FIELD,
        "api_pid": args.api_pid,
        "image": {
            "filename": "synthetic-prescription.png",
            "content_type": "image/png",
            "bytes": len(image_bytes),
            "sha256": image_sha256,
            "source": "local deterministic OpenCV/NumPy generator",
        },
        "warmup": {
            "status_code": warmup_response.status_code,
            "included_in_measurements": False,
            "temporary_directory_cleanup": warmup_cleanup,
        },
        "requests_per_level": args.requests_per_level,
        "request_timeouts_seconds": {
            "connect": HTTP_TIMEOUT.connect,
            "read": HTTP_TIMEOUT.read,
            "write": HTTP_TIMEOUT.write,
            "pool": HTTP_TIMEOUT.pool,
            "overall": OVERALL_REQUEST_TIMEOUT_SECONDS,
        },
        "process_measurements_are_sampled_estimates": True,
        "process_sampling_interval_seconds": SAMPLE_INTERVAL_SECONDS,
        "levels": level_results,
    }


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def bounded_request_count(value: str) -> int:
    parsed = positive_int(value)
    if parsed > MAX_REQUESTS_PER_LEVEL:
        raise argparse.ArgumentTypeError(
            f"must not exceed {MAX_REQUESTS_PER_LEVEL} requests per level"
        )
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run bounded local HTTP measurements against a separately running "
            "Uvicorn API. Maximum is 20 requests at each selected level."
        )
    )
    parser.add_argument("--api-pid", type=positive_int, required=True)
    parser.add_argument("--temp-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        choices=DEFAULT_LEVELS,
        default=list(DEFAULT_LEVELS),
    )
    parser.add_argument(
        "--requests-per-level",
        type=bounded_request_count,
        default=DEFAULT_REQUESTS_PER_LEVEL,
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON report path; without it, the report is printed.",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if len(set(args.levels)) != len(args.levels):
        parser.error("--levels must not contain duplicates")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if os.name != "nt":
        print(
            "This harness requires Windows process APIs for its process metrics.",
            file=sys.stderr,
        )
        return 2

    try:
        report = asyncio.run(run_measurements(args))
    except HarnessError as error:
        print(f"Measurement aborted: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Measurement interrupted; no cleanup files were deleted.", file=sys.stderr)
        return 130

    rendered_report = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered_report + "\n", encoding="utf-8")
        except OSError as error:
            print(
                f"Could not write JSON report ({type(error).__name__}).",
                file=sys.stderr,
            )
            return 2
    print(rendered_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
