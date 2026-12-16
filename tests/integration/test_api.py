"""Integration tests for the FastAPI document-processing endpoints."""

import asyncio
import logging
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Event, Lock, get_ident

import anyio
import pytest
from fastapi import HTTPException, Response, UploadFile
from fastapi.testclient import TestClient
from PIL import Image

from app.api.admission import (
    MAX_CONCURRENCY_ENV,
    MAX_WAITING_ENV,
    WAIT_TIMEOUT_ENV,
    PipelineAdmission,
    PipelineAdmissionConfigurationError,
    PipelineAdmissionSettings,
)
from app.api.dependencies import (
    get_pipeline_admission,
    get_prescription_pipeline,
)
from app.api.main import app
from app.api.middleware import (
    REQUEST_ID_HEADER,
    RequestIdMiddleware,
    get_request_id,
)
from app.api.routes import prescriptions
from app.api.routes.prescriptions import (
    MAX_UPLOAD_SIZE_BYTES,
    extract_prescription,
)
from app.core.logging import RequestIdFilter, configure_application_logging
from app.ocr.tesseract_engine import (
    ImageReadError,
    TesseractOCRError,
    TesseractReadinessError,
    UnsupportedImageFormatError,
)
from app.preprocessing.image_preprocessor import (
    ImageLoadError,
    ImagePreprocessingError,
)
from app.schemas.prescription import PrescriptionExtraction
from app.services.prescription_pipeline import (
    PrescriptionPipeline,
    PrescriptionPipelineError,
)
from tests.integration.test_prescription_pipeline_integration import (
    create_synthetic_prescription,
)


class FakeTesseractOCREngine:
    def __init__(self) -> None:
        self.readiness_error: Exception | None = None
        self.readiness_check_count = 0

    def check_readiness(self) -> None:
        self.readiness_check_count += 1
        if self.readiness_error is not None:
            raise self.readiness_error


class FakePrescriptionPipeline:
    def __init__(self) -> None:
        self.error: Exception | None = None
        self.ocr_engine = FakeTesseractOCREngine()
        self.result = PrescriptionExtraction(
            document_type="prescription",
            patient_name="SYNTHETIC PATIENT",
            medication="SYNTHETIC MEDICATION",
            dosage="10 MG",
        )
        self.processed_path: Path | None = None
        self.path_existed_during_processing = False
        self.processing_thread_id: int | None = None

    def process(self, image_path: str | Path) -> PrescriptionExtraction:
        self.processing_thread_id = get_ident()
        self.processed_path = Path(image_path)
        self.path_existed_during_processing = self.processed_path.is_file()
        if self.error is not None:
            raise self.error
        return self.result


class RejectingPipelineAdmission(PipelineAdmission):
    def __init__(self) -> None:
        pass

    def try_reserve(self) -> bool:
        return False

    def release_reservation(self) -> None:
        raise AssertionError("A rejected reservation must not be released.")


@pytest.fixture
def api_client() -> tuple[TestClient, FakePrescriptionPipeline]:
    pipeline = FakePrescriptionPipeline()
    app.dependency_overrides[get_prescription_pipeline] = lambda: pipeline
    with TestClient(app) as client:
        yield client, pipeline
    app.dependency_overrides.pop(get_prescription_pipeline, None)


def clear_pipeline_admission_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        MAX_CONCURRENCY_ENV,
        MAX_WAITING_ENV,
        WAIT_TIMEOUT_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


def test_lifespan_disables_admission_when_environment_is_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_pipeline_admission_environment(monkeypatch)

    with TestClient(app):
        assert app.state.pipeline_admission is None

    assert app.state.pipeline_admission is None


def test_lifespan_initializes_and_resets_pipeline_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_pipeline_admission_environment(monkeypatch)
    monkeypatch.setenv(MAX_CONCURRENCY_ENV, "2")
    monkeypatch.setenv(MAX_WAITING_ENV, "3")
    monkeypatch.setenv(WAIT_TIMEOUT_ENV, "4.5")

    with TestClient(app):
        admission = app.state.pipeline_admission
        assert isinstance(admission, PipelineAdmission)
        assert admission.settings == PipelineAdmissionSettings(
            max_concurrency=2,
            max_waiting=3,
            wait_timeout_seconds=4.5,
        )

    assert app.state.pipeline_admission is None


def test_lifespan_rejects_invalid_pipeline_admission_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_pipeline_admission_environment(monkeypatch)
    monkeypatch.setenv(MAX_CONCURRENCY_ENV, "invalid")

    with pytest.raises(
        PipelineAdmissionConfigurationError,
        match=f"{MAX_CONCURRENCY_ENV} must be a positive integer",
    ):
        with TestClient(app):
            pytest.fail("Application startup must reject invalid configuration.")

    assert app.state.pipeline_admission is None


def create_image_bytes(image_format: str = "PNG") -> bytes:
    image_buffer = BytesIO()
    Image.new("RGB", (20, 20), color="white").save(image_buffer, format=image_format)
    return image_buffer.getvalue()


def test_endpoint_closes_upload_and_offloads_pipeline() -> None:
    upload = UploadFile(
        filename="document.png",
        file=BytesIO(create_image_bytes()),
    )
    pipeline = FakePrescriptionPipeline()
    event_loop_thread_id = get_ident()

    result = asyncio.run(extract_prescription(upload, pipeline, admission=None))

    assert result == pipeline.result
    assert upload.file.closed
    assert pipeline.processing_thread_id != event_loop_thread_id
    assert pipeline.processed_path is not None
    assert not pipeline.processed_path.exists()


@pytest.mark.parametrize(
    ("contents", "expected_status"),
    [
        (b"", 400),
        (b"x" * (MAX_UPLOAD_SIZE_BYTES + 1), 413),
    ],
    ids=["empty-upload", "oversized-upload"],
)
def test_endpoint_closes_upload_after_rejection(
    contents: bytes, expected_status: int
) -> None:
    upload = UploadFile(filename="document.png", file=BytesIO(contents))

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            extract_prescription(
                upload, FakePrescriptionPipeline(), admission=None
            )
        )

    assert error.value.status_code == expected_status
    assert upload.file.closed


def test_endpoint_closes_upload_after_pipeline_failure() -> None:
    upload = UploadFile(
        filename="document.png",
        file=BytesIO(create_image_bytes()),
    )
    pipeline = FakePrescriptionPipeline()
    pipeline.error = ValueError(
        "Duplicate labels for field 'patient_name' are not allowed."
    )

    with pytest.raises(HTTPException) as error:
        asyncio.run(extract_prescription(upload, pipeline, admission=None))

    assert error.value.status_code == 422
    assert upload.file.closed
    assert pipeline.processed_path is not None
    assert not pipeline.processed_path.exists()


def test_image_at_pixel_limit_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prescriptions, "MAX_IMAGE_PIXELS", 20 * 20)
    upload = UploadFile(
        filename="document.png",
        file=BytesIO(create_image_bytes()),
    )
    pipeline = FakePrescriptionPipeline()

    result = asyncio.run(extract_prescription(upload, pipeline, admission=None))

    assert result == pipeline.result
    assert pipeline.path_existed_during_processing


def test_image_over_pixel_limit_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prescriptions, "MAX_IMAGE_PIXELS", (20 * 20) - 1)
    upload = UploadFile(
        filename="document.png",
        file=BytesIO(create_image_bytes()),
    )

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            extract_prescription(
                upload, FakePrescriptionPipeline(), admission=None
            )
        )

    assert error.value.status_code == 400
    assert error.value.detail == "Uploaded image dimensions exceed the supported limit."
    assert upload.file.closed


def test_image_validation_runs_in_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_loop_thread_ids: list[int] = []
    validation_thread_ids: list[int] = []
    original_validation = prescriptions._validate_image_content

    def record_validation_thread(image_path: Path) -> str:
        validation_thread_ids.append(get_ident())
        return original_validation(image_path)

    monkeypatch.setattr(
        prescriptions, "_validate_image_content", record_validation_thread
    )
    upload = UploadFile(
        filename="document.png",
        file=BytesIO(create_image_bytes()),
    )

    async def process_request() -> PrescriptionExtraction:
        event_loop_thread_ids.append(get_ident())
        return await extract_prescription(
            upload, FakePrescriptionPipeline(), admission=None
        )

    asyncio.run(process_request())

    assert validation_thread_ids
    assert event_loop_thread_ids
    assert validation_thread_ids[0] != event_loop_thread_ids[0]


def test_health_returns_ok(api_client: tuple[TestClient, FakePrescriptionPipeline]) -> None:
    client, pipeline = api_client

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert pipeline.ocr_engine.readiness_check_count == 0


def test_ready_uses_injected_pipeline_engine_and_preserves_request_id(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, pipeline = api_client
    request_id = "readiness-success-123"

    response = client.get(
        "/ready",
        headers={REQUEST_ID_HEADER: request_id},
    )

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}
    assert response.headers[REQUEST_ID_HEADER] == request_id
    assert pipeline.ocr_engine.readiness_check_count == 1
    assert pipeline.processed_path is None


def test_ready_returns_safe_unavailable_response_and_preserves_request_id(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, pipeline = api_client
    private_error = "private executable path and subprocess output"
    pipeline.ocr_engine.readiness_error = TesseractReadinessError(private_error)
    request_id = "readiness-failure-123"

    response = client.get(
        "/ready",
        headers={REQUEST_ID_HEADER: request_id},
    )

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready"}
    assert response.headers[REQUEST_ID_HEADER] == request_id
    assert private_error not in response.text
    assert pipeline.ocr_engine.readiness_check_count == 1
    assert pipeline.processed_path is None


def test_ready_returns_safe_unavailable_response_for_unexpected_exception(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, pipeline = api_client
    private_error = "private executable path and subprocess output"
    pipeline.ocr_engine.readiness_error = RuntimeError(private_error)
    request_id = "readiness-unexpected-123"

    response = client.get(
        "/ready",
        headers={REQUEST_ID_HEADER: request_id},
    )

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready"}
    assert response.headers[REQUEST_ID_HEADER] == request_id
    assert private_error not in response.text
    assert pipeline.ocr_engine.readiness_check_count == 1


def test_upload_returns_pipeline_result_and_cleans_temporary_file(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, pipeline = api_client

    response = client.post(
        "/api/v1/prescriptions/extract",
        files={"file": ("untrusted-name.png", create_image_bytes(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json() == pipeline.result.model_dump()
    assert pipeline.path_existed_during_processing
    assert pipeline.processed_path is not None
    assert pipeline.processed_path.name != "untrusted-name.png"
    assert not pipeline.processed_path.exists()


def test_real_pipeline_extracts_synthetic_prescription_through_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = create_synthetic_prescription(tmp_path)
    pipeline = PrescriptionPipeline()
    original_process = pipeline.process
    staged_paths: list[Path] = []

    def record_staged_path(image_path: str | Path) -> PrescriptionExtraction:
        staged_paths.append(Path(image_path))
        return original_process(image_path)

    monkeypatch.setattr(pipeline, "process", record_staged_path)
    monkeypatch.setitem(
        app.dependency_overrides,
        get_prescription_pipeline,
        lambda: pipeline,
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/prescriptions/extract",
            files={
                "file": (
                    image_path.name,
                    image_path.read_bytes(),
                    "image/png",
                )
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "document_type": "prescription",
        "patient_name": "JOHN DOE",
        "medication": "PARACETAMOL",
        "dosage": "500 MG",
    }
    assert len(staged_paths) == 1
    assert not staged_paths[0].exists()


def test_empty_upload_is_rejected(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, pipeline = api_client

    response = client.post(
        "/api/v1/prescriptions/extract",
        files={"file": ("empty.png", b"", "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty."
    assert pipeline.processed_path is None


def test_unsupported_image_format_is_rejected(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, pipeline = api_client

    response = client.post(
        "/api/v1/prescriptions/extract",
        files={"file": ("looks-like.png", create_image_bytes("PPM"), "image/png")},
    )

    assert response.status_code == 415
    assert response.json()["detail"] == "Uploaded image format is not supported."
    assert pipeline.processed_path is None


def test_corrupt_image_is_rejected(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, pipeline = api_client

    response = client.post(
        "/api/v1/prescriptions/extract",
        files={"file": ("corrupt.png", b"not an image", "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is not a valid image."
    assert pipeline.processed_path is None


def test_oversized_upload_is_rejected(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, pipeline = api_client

    response = client.post(
        "/api/v1/prescriptions/extract",
        files={
            "file": (
                "large.png",
                b"x" * (MAX_UPLOAD_SIZE_BYTES + 1),
                "image/png",
            )
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "Upload exceeds the 10 MiB size limit."
    assert pipeline.processed_path is None


def test_duplicate_labels_return_client_error_and_clean_temporary_file(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, pipeline = api_client
    pipeline.error = ValueError(
        "Duplicate labels for field 'patient_name' are not allowed."
    )

    response = client.post(
        "/api/v1/prescriptions/extract",
        files={"file": ("document.png", create_image_bytes(), "image/png")},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Document contains duplicate prescription labels; "
        "ambiguous fields cannot be extracted."
    )
    assert pipeline.path_existed_during_processing
    assert pipeline.processed_path is not None
    assert not pipeline.processed_path.exists()


@pytest.mark.parametrize(
    ("pipeline_error", "status_code", "expected_detail"),
    [
        (
            UnsupportedImageFormatError("private/path/document"),
            415,
            "Uploaded image format is not supported.",
        ),
        (
            ImageReadError("private/path/document"),
            400,
            "Uploaded file is not a readable image.",
        ),
        (
            ImagePreprocessingError("private/path/document"),
            400,
            "Uploaded file is not a readable image.",
        ),
        (
            TesseractOCRError("private/path/document"),
            503,
            "OCR processing is temporarily unavailable.",
        ),
        (
            PrescriptionPipelineError("private/path/document"),
            500,
            "Document processing failed.",
        ),
    ],
)
def test_known_pipeline_errors_return_safe_responses(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
    pipeline_error: Exception,
    status_code: int,
    expected_detail: str,
) -> None:
    client, pipeline = api_client
    pipeline.error = pipeline_error

    response = client.post(
        "/api/v1/prescriptions/extract",
        files={"file": ("document.png", create_image_bytes(), "image/png")},
    )

    assert response.status_code == status_code
    assert response.json()["detail"] == expected_detail
    assert str(pipeline_error) not in response.text
    assert pipeline.processed_path is not None
    assert not pipeline.processed_path.exists()


def test_api_documentation_pages_are_available(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, _ = api_client

    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_openapi_application_metadata(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, _ = api_client

    openapi = client.get("/openapi.json").json()

    assert openapi["info"]["title"] == "AI-Powered Document Intelligence API"
    assert openapi["info"]["version"] == "1.0.0"


def test_openapi_documents_health_response(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, _ = api_client

    openapi = client.get("/openapi.json").json()
    health = openapi["paths"]["/health"]["get"]
    success = health["responses"]["200"]

    assert health["summary"] == "Report application health"
    assert success["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/HealthResponse"
    }
    assert "status" in openapi["components"]["schemas"]["HealthResponse"]["properties"]


def test_openapi_documents_prescription_operation(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, _ = api_client

    openapi = client.get("/openapi.json").json()
    operation = openapi["paths"]["/api/v1/prescriptions/extract"]["post"]

    assert operation["summary"] == "Extract prescription fields from an uploaded image"
    assert operation["operationId"] == "extract_prescription"


def test_openapi_documents_multipart_upload_and_success_schema(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, _ = api_client

    openapi = client.get("/openapi.json").json()
    operation = openapi["paths"]["/api/v1/prescriptions/extract"]["post"]
    request_body = operation["requestBody"]
    multipart_schema = request_body["content"]["multipart/form-data"]["schema"]
    multipart_schema_ref = multipart_schema["$ref"].rsplit("/", 1)[-1]
    multipart_schema = openapi["components"]["schemas"][multipart_schema_ref]

    assert request_body["required"] is True
    assert "file" in multipart_schema["required"]
    assert "file" in multipart_schema["properties"]
    assert multipart_schema["properties"]["file"]["type"] == "string"
    assert multipart_schema["properties"]["file"]["format"] == "binary"
    assert operation["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/PrescriptionExtraction"
    }


def test_openapi_documents_nullable_prescription_fields(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, _ = api_client

    openapi = client.get("/openapi.json").json()
    schema = openapi["components"]["schemas"]["PrescriptionExtraction"]
    properties = schema["properties"]

    assert "document_type" in properties
    assert properties["document_type"]["const"] == "prescription"
    for field_name in ("patient_name", "medication", "dosage"):
        field_schema = properties[field_name]
        nullable_types = [
            option["type"]
            for option in field_schema["anyOf"]
        ]
        assert "string" in nullable_types
        assert "null" in nullable_types
        assert field_name not in schema["required"]
        assert next(
            option["minLength"]
            for option in field_schema["anyOf"]
            if option["type"] == "string"
        ) == 1


@pytest.mark.parametrize("status_code", ["400", "413", "415", "422", "500", "503"])
def test_openapi_documents_prescription_error_status(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
    status_code: str,
) -> None:
    client, _ = api_client

    openapi = client.get("/openapi.json").json()
    operation = openapi["paths"]["/api/v1/prescriptions/extract"]["post"]
    error_schema = operation["responses"][status_code]["content"]["application/json"]["schema"]

    if status_code == "422":
        assert error_schema["anyOf"] == [
            {"$ref": "#/components/schemas/ErrorResponse"},
            {"$ref": "#/components/schemas/HTTPValidationError"},
        ]
        return

    assert error_schema == {"$ref": "#/components/schemas/ErrorResponse"}


def test_request_without_id_receives_uuid4_header(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, _ = api_client

    response = client.get("/health")

    request_id = response.headers["X-Request-ID"]
    assert str(uuid.UUID(request_id)) == request_id
    assert uuid.UUID(request_id).version == 4


def test_valid_incoming_request_id_is_returned_unchanged(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    client, _ = api_client

    response = client.get(
        "/health",
        headers={REQUEST_ID_HEADER: "client_request-123.abc"},
    )

    assert response.headers["X-Request-ID"] == "client_request-123.abc"


def test_invalid_request_id_is_replaced_by_generated_uuid() -> None:
    async def app(scope: dict[str, object], receive: object, send: object) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )
        await send({"type": "http.response.body", "body": b""})

    messages: list[dict[str, object]] = []

    async def send(message: dict[str, object]) -> None:
        messages.append(message)

    middleware = RequestIdMiddleware(app)
    scope = {
        "type": "http",
        "headers": [(b"x-request-id", b"bad\r\nid")],
    }

    asyncio.run(middleware(scope, None, send))

    headers = dict(messages[0]["headers"])
    request_id = headers[b"x-request-id"].decode("ascii")
    assert str(uuid.UUID(request_id)) == request_id
    assert uuid.UUID(request_id).version == 4


@pytest.mark.parametrize(
    ("url", "files", "pipeline_error", "expected_status"),
    [
        (
            "/api/v1/prescriptions/extract",
            {"file": ("empty.png", b"", "image/png")},
            None,
            400,
        ),
        (
            "/api/v1/prescriptions/extract",
            {"file": ("large.png", b"x" * (MAX_UPLOAD_SIZE_BYTES + 1), "image/png")},
            None,
            413,
        ),
        (
            "/api/v1/prescriptions/extract",
            {"file": ("unsupported.ppm", create_image_bytes("PPM"), "image/png")},
            None,
            415,
        ),
        (
            "/api/v1/prescriptions/extract",
            {"file": ("document.png", create_image_bytes(), "image/png")},
            ValueError("Duplicate labels for field 'patient_name' are not allowed."),
            422,
        ),
        (
            "/api/v1/prescriptions/extract",
            {"file": ("document.png", create_image_bytes(), "image/png")},
            TesseractOCRError("private/path/document"),
            503,
        ),
    ],
)
def test_http_error_responses_include_request_id(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
    url: str,
    files: dict[str, tuple[str, bytes, str]],
    pipeline_error: Exception | None,
    expected_status: int,
) -> None:
    client, pipeline = api_client
    pipeline.error = pipeline_error

    response = client.post(url, files=files)

    assert response.status_code == expected_status
    assert response.headers["X-Request-ID"]
    uuid.UUID(response.headers["X-Request-ID"])


def test_contextvar_is_reset_after_request() -> None:
    observed: list[str | None] = []

    async def app(scope: dict[str, object], receive: object, send: object) -> None:
        observed.append(get_request_id())
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )
        await send({"type": "http.response.body", "body": b""})

    async def run() -> None:
        middleware = RequestIdMiddleware(app)
        await middleware(
            {"type": "http", "headers": [(b"x-request-id", b"reset-check")]},
            None,
            lambda message: asyncio.sleep(0),
        )

    asyncio.run(run())

    assert observed == ["reset-check"]
    assert get_request_id() is None


def test_contextvar_is_reset_after_request_exception() -> None:
    async def app(scope: dict[str, object], receive: object, send: object) -> None:
        assert get_request_id() == "exception-request"
        raise RuntimeError("synthetic failure")

    async def run() -> None:
        middleware = RequestIdMiddleware(app)
        await middleware(
            {"type": "http", "headers": [(b"x-request-id", b"exception-request")]},
            None,
            lambda message: asyncio.sleep(0),
        )

    with pytest.raises(RuntimeError, match="synthetic failure"):
        asyncio.run(run())

    assert get_request_id() is None


def test_concurrent_requests_do_not_leak_request_ids() -> None:
    observed: dict[str, str | None] = {}

    async def app(scope: dict[str, object], receive: object, send: object) -> None:
        path = scope["path"]
        await asyncio.sleep(0.01 if path == "/slow" else 0)
        observed[path] = get_request_id()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )
        await send({"type": "http.response.body", "body": b""})

    async def send(message: dict[str, object]) -> None:
        await asyncio.sleep(0)

    async def run() -> None:
        middleware = RequestIdMiddleware(app)
        await asyncio.gather(
            middleware(
                {
                    "type": "http",
                    "path": "/slow",
                    "headers": [(b"x-request-id", b"slow-request")],
                },
                None,
                send,
            ),
            middleware(
                {
                    "type": "http",
                    "path": "/fast",
                    "headers": [(b"x-request-id", b"fast-request")],
                },
                None,
                send,
            ),
        )

    asyncio.run(run())

    assert observed == {
        "/slow": "slow-request",
        "/fast": "fast-request",
    }


def test_non_http_scope_is_passed_through() -> None:
    observed: list[dict[str, object]] = []

    async def app(scope: dict[str, object], receive: object, send: object) -> None:
        observed.append(scope)

    scope = {"type": "websocket", "path": "/ws"}

    asyncio.run(RequestIdMiddleware(app)(scope, None, None))

    assert observed == [scope]


def test_application_log_record_includes_request_id_without_sensitive_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    logger = logging.getLogger("app.api.test")

    async def app(scope: dict[str, object], receive: object, send: object) -> None:
        logger.info("Prescription upload accepted")
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )
        await send({"type": "http.response.body", "body": b""})

    async def send(message: dict[str, object]) -> None:
        await asyncio.sleep(0)

    caplog.handler.addFilter(RequestIdFilter())
    logger.addHandler(caplog.handler)
    logger.setLevel(logging.INFO)
    try:
        with caplog.at_level(logging.INFO, logger="app.api.test"):
            asyncio.run(
                RequestIdMiddleware(app)(
                    {
                        "type": "http",
                        "headers": [(b"x-request-id", b"log-request-123")],
                    },
                    None,
                    send,
                )
            )
    finally:
        logger.removeHandler(caplog.handler)

    record = next(item for item in caplog.records if item.name == "app.api.test")
    assert getattr(record, "request_id") == "log-request-123"
    assert "Prescription upload accepted" in record.message


def test_repeated_logging_configuration_does_not_duplicate_handlers() -> None:
    logger = logging.getLogger("app")
    before = len(logger.handlers)

    configure_application_logging()
    configure_application_logging()

    app_handlers = [
        handler
        for handler in logger.handlers
        if getattr(handler, "_document_intelligence_app_handler", False)
    ]
    assert len(logger.handlers) == before
    assert len(app_handlers) == 1


def test_log_outside_http_request_uses_dash_request_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.handler.addFilter(RequestIdFilter())

    logger = logging.getLogger("app.api.outside")
    logger.addHandler(caplog.handler)
    logger.setLevel(logging.INFO)
    try:
        with caplog.at_level(logging.INFO, logger="app.api.outside"):
            logger.info("outside request")
    finally:
        logger.removeHandler(caplog.handler)

    record = next(item for item in caplog.records if item.name == "app.api.outside")
    assert getattr(record, "request_id") == "-"


def test_unexpected_exception_response_has_request_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    synthetic_message = "private synthetic API key patient-name OCR-text temporary-path"

    @app.get("/_test_unexpected_exception")
    def unexpected_exception_route() -> dict[str, str]:
        raise RuntimeError(synthetic_message)

    app_logger = logging.getLogger("app")
    caplog.handler.addFilter(RequestIdFilter())
    app_logger.addHandler(caplog.handler)
    app_logger.setLevel(logging.INFO)
    try:
        with caplog.at_level(logging.INFO, logger="app"):
            with TestClient(app, raise_server_exceptions=False) as client:
                response = client.get("/_test_unexpected_exception")
    finally:
        app_logger.removeHandler(caplog.handler)
        app.router.routes = [
            route
            for route in app.router.routes
            if getattr(route, "path", None) != "/_test_unexpected_exception"
        ]

    assert response.status_code == 500
    assert response.text == "Internal Server Error"
    request_ids = [
        value
        for name, value in response.headers.raw
        if name.lower() == b"x-request-id"
    ]
    assert len(request_ids) == 1
    uuid.UUID(request_ids[0].decode("ascii"))

    records = [
        record
        for record in caplog.records
        if record.name == "app"
        and "event=unexpected_failure" in record.message
    ]
    assert len(records) == 1
    record = records[0]
    assert "stage=api" in record.message
    assert "outcome=failed" in record.message
    assert "status_code=500" in record.message
    assert "exception_type=RuntimeError" in record.message
    assert getattr(record, "request_id", "-") != "-"
    assert synthetic_message not in record.message
    assert "synthetic" not in record.message
    assert getattr(record, "request_id") == request_ids[0].decode("ascii")


def test_missing_multipart_file_has_validation_body_and_request_id(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, _ = api_client

    app_logger = logging.getLogger("app")
    caplog.handler.addFilter(RequestIdFilter())
    app_logger.addHandler(caplog.handler)
    app_logger.setLevel(logging.INFO)
    try:
        with caplog.at_level(logging.INFO, logger="app"):
            response = client.post("/api/v1/prescriptions/extract")
    finally:
        app_logger.removeHandler(caplog.handler)

    assert response.status_code == 422
    assert response.json() == {
        "detail": [
            {
                "type": "missing",
                "loc": ["body", "file"],
                "msg": "Field required",
                "input": None,
            }
        ]
    }
    request_ids = [
        value
        for name, value in response.headers.raw
        if name.lower() == b"x-request-id"
    ]
    assert len(request_ids) == 1
    uuid.UUID(request_ids[0].decode("ascii"))

    records = [
        record
        for record in caplog.records
        if record.name == "app"
        and "event=request_failed" in record.message
        and "stage=request_validation" in record.message
    ]
    assert len(records) == 1
    record = records[0]
    assert "outcome=rejected" in record.message
    assert "status_code=422" in record.message
    assert "exception_type=RequestValidationError" in record.message
    assert getattr(record, "request_id", "-") != "-"
    assert getattr(record, "request_id") == request_ids[0].decode("ascii")

    captured_text = "\n".join(
        item.message
        for item in caplog.records
        if item.name == "app"
    )
    assert "Field required" not in captured_text
    assert "missing" not in captured_text
    assert "loc" not in captured_text
    uuid.UUID(request_ids[0].decode("ascii"))


def test_duplicate_downstream_request_id_is_replaced(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
) -> None:
    @app.get("/_test_duplicate_request_id")
    def duplicate_request_id_route() -> Response:
        return Response(
            content=b"ok",
            headers={
                "X-Request-ID": "downstream-id",
                "Cache-Control": "private",
            },
        )

    try:
        with TestClient(app) as client:
            response = client.get(
                "/_test_duplicate_request_id",
                headers={REQUEST_ID_HEADER: "accepted-request-id"},
            )
    finally:
        app.router.routes = [
            route
            for route in app.router.routes
            if getattr(route, "path", None) != "/_test_duplicate_request_id"
        ]

    request_ids = [
        value
        for name, value in response.headers.raw
        if name.lower() == b"x-request-id"
    ]
    assert len(request_ids) == 1
    assert request_ids[0] == b"accepted-request-id"
    assert response.headers["Cache-Control"] == "private"


def get_application_log_records(
    caplog: pytest.LogCaptureFixture,
) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == "app"
    ]


def test_successful_processing_emits_started_and_completed_events(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, pipeline = api_client
    app_logger = logging.getLogger("app")
    caplog.handler.addFilter(RequestIdFilter())
    app_logger.addHandler(caplog.handler)
    app_logger.setLevel(logging.INFO)

    try:
        with caplog.at_level(logging.INFO, logger="app"):
            response = client.post(
                "/api/v1/prescriptions/extract",
                files={
                    "file": (
                        "synthetic-document.png",
                        create_image_bytes(),
                        "image/png",
                    )
                },
            )
    finally:
        app_logger.removeHandler(caplog.handler)

    assert response.status_code == 200
    assert response.json() == pipeline.result.model_dump()

    records = get_application_log_records(caplog)
    events = [record for record in records if "event=" in record.message]
    assert len([record for record in events if "event=processing_started" in record.message]) == 1
    assert len([record for record in events if "event=processing_completed" in record.message]) == 1

    request_ids = {
        getattr(record, "request_id", "-")
        for record in events
    }
    assert len(request_ids) == 1
    assert "-" not in request_ids


@pytest.mark.parametrize(
    ("pipeline_error", "files", "status_code", "stage", "outcome", "exception_type"),
    [
        (
            ImageLoadError("private/path/document"),
            {"file": ("document.png", create_image_bytes(), "image/png")},
            400,
            "preprocessing",
            "rejected",
            "ImageLoadError",
        ),
        (
            ImagePreprocessingError("private/path/document"),
            {"file": ("document.png", create_image_bytes(), "image/png")},
            400,
            "preprocessing",
            "rejected",
            "ImagePreprocessingError",
        ),
        (
            ImageReadError("private/path/document"),
            {"file": ("document.png", create_image_bytes(), "image/png")},
            400,
            "image_validation",
            "rejected",
            "ImageReadError",
        ),
        (
            None,
            {"file": ("empty.png", b"", "image/png")},
            400,
            "upload_staging",
            "rejected",
            "HTTPException",
        ),
        (
            None,
            {
                "file": (
                    "large.png",
                    b"x" * (MAX_UPLOAD_SIZE_BYTES + 1),
                    "image/png",
                )
            },
            413,
            "upload_staging",
            "rejected",
            "HTTPException",
        ),
        (
            None,
            {"file": ("unsupported.ppm", create_image_bytes("PPM"), "image/png")},
            415,
            "image_validation",
            "rejected",
            "HTTPException",
        ),
        (
            ValueError("Duplicate labels for field 'patient_name' are not allowed."),
            {"file": ("document.png", create_image_bytes(), "image/png")},
            422,
            "extraction",
            "rejected",
            "ValueError",
        ),
        (
            TesseractOCRError("synthetic OCR private failure"),
            {"file": ("document.png", create_image_bytes(), "image/png")},
            503,
            "ocr",
            "rejected",
            "TesseractOCRError",
        ),
        (
            PrescriptionPipelineError("synthetic pipeline private failure"),
            {"file": ("document.png", create_image_bytes(), "image/png")},
            500,
            "pipeline",
            "failed",
            "PrescriptionPipelineError",
        ),
    ],
)
def test_known_failures_emit_one_safe_request_failed_event(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
    caplog: pytest.LogCaptureFixture,
    pipeline_error: Exception | None,
    files: dict[str, tuple[str, bytes, str]],
    status_code: int,
    stage: str,
    outcome: str,
    exception_type: str,
) -> None:
    client, pipeline = api_client
    pipeline.error = pipeline_error
    app_logger = logging.getLogger("app")
    caplog.handler.addFilter(RequestIdFilter())
    app_logger.addHandler(caplog.handler)
    app_logger.setLevel(logging.INFO)

    try:
        with caplog.at_level(logging.INFO, logger="app"):
            response = client.post(
                "/api/v1/prescriptions/extract",
                files=files,
            )
    finally:
        app_logger.removeHandler(caplog.handler)

    assert response.status_code == status_code
    assert "detail" in response.json()

    records = get_application_log_records(caplog)
    failures = [
        record
        for record in records
        if "event=request_failed" in record.message
    ]
    assert len(failures) == 1

    failure = failures[0]
    assert f"stage={stage}" in failure.message
    assert f"outcome={outcome}" in failure.message
    assert f"status_code={status_code}" in failure.message
    assert f"exception_type={exception_type}" in failure.message
    assert getattr(failure, "request_id", "-") != "-"


def test_diagnostic_events_do_not_include_sensitive_synthetic_values(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, pipeline = api_client
    synthetic_filename = "PATIENT-JANE-SYNTHETIC.png"
    synthetic_private_value = (
        "synthetic-patient-name synthetic-medication "
        "synthetic-dosage synthetic-api-key temporary-secret-path"
    )
    pipeline.error = ValueError(synthetic_private_value)
    app_logger = logging.getLogger("app")
    caplog.handler.addFilter(RequestIdFilter())
    app_logger.addHandler(caplog.handler)
    app_logger.setLevel(logging.INFO)

    try:
        with caplog.at_level(logging.INFO, logger="app"):
            response = client.post(
                "/api/v1/prescriptions/extract",
                files={
                    "file": (
                        synthetic_filename,
                        create_image_bytes(),
                        "image/png",
                    )
                },
            )
    finally:
        app_logger.removeHandler(caplog.handler)

    assert response.status_code == 422
    assert response.json() == {
        "detail": "Document text could not be interpreted as a prescription."
    }

    captured_text = "\n".join(
        record.message
        for record in get_application_log_records(caplog)
    )
    for sensitive_value in (
        synthetic_filename,
        "synthetic-patient-name",
        "synthetic-medication",
        "synthetic-dosage",
        "synthetic-api-key",
        "temporary-secret-path",
    ):
        assert sensitive_value not in captured_text


def test_immediate_admission_rejection_closes_upload_before_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    upload = UploadFile(
        filename="synthetic-private-name.png",
        file=BytesIO(create_image_bytes()),
    )

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            extract_prescription(
                upload,
                FakePrescriptionPipeline(),
                RejectingPipelineAdmission(),
            )
        )

    assert error.value.status_code == 503
    assert error.value.detail == (
        "Document processing is temporarily at capacity. Please retry shortly."
    )
    assert upload.file.closed
    assert list(tmp_path.iterdir()) == []


def test_http_admission_rejection_preserves_request_id_and_safe_logging(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setitem(
        app.dependency_overrides,
        get_pipeline_admission,
        lambda: RejectingPipelineAdmission(),
    )
    request_id = str(uuid.uuid4())
    app_logger = logging.getLogger("app")
    caplog.handler.addFilter(RequestIdFilter())
    app_logger.addHandler(caplog.handler)
    app_logger.setLevel(logging.INFO)

    try:
        with caplog.at_level(logging.INFO, logger="app"):
            response = client.post(
                "/api/v1/prescriptions/extract",
                headers={REQUEST_ID_HEADER: request_id},
                files={
                    "file": (
                        "SENSITIVE-SYNTHETIC-FILENAME.png",
                        create_image_bytes(),
                        "image/png",
                    )
                },
            )
    finally:
        app_logger.removeHandler(caplog.handler)
        app.dependency_overrides.pop(get_pipeline_admission, None)

    assert response.status_code == 503
    assert response.json() == {
        "detail": (
            "Document processing is temporarily at capacity. "
            "Please retry shortly."
        )
    }
    assert response.headers[REQUEST_ID_HEADER] == request_id
    assert "retry-after" not in response.headers
    assert list(tmp_path.iterdir()) == []

    failures = [
        record
        for record in get_application_log_records(caplog)
        if "event=request_failed" in record.message
        and "stage=admission_control" in record.message
    ]
    assert len(failures) == 1
    assert "outcome=rejected" in failures[0].message
    assert "status_code=503" in failures[0].message
    assert "reason=capacity_full" in failures[0].message
    assert failures[0].request_id == request_id
    assert "SENSITIVE-SYNTHETIC-FILENAME" not in failures[0].message


def test_active_slot_timeout_returns_503_and_cleans_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    admission = PipelineAdmission(
        PipelineAdmissionSettings(
            max_concurrency=1,
            max_waiting=0,
            wait_timeout_seconds=0.01,
        )
    )
    upload = UploadFile(
        filename="document.png",
        file=BytesIO(create_image_bytes()),
    )
    pipeline = FakePrescriptionPipeline()

    async def run_request() -> None:
        async with admission.active_slot():
            with pytest.raises(HTTPException) as error:
                await extract_prescription(upload, pipeline, admission)
            assert error.value.status_code == 503
            assert error.value.detail == (
                "Document processing is temporarily at capacity. "
                "Please retry shortly."
            )

        assert admission.try_reserve()
        admission.release_reservation()

    app_logger = logging.getLogger("app")
    caplog.handler.addFilter(RequestIdFilter())
    app_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="app"):
            asyncio.run(run_request())
    finally:
        app_logger.removeHandler(caplog.handler)

    assert upload.file.closed
    assert pipeline.processed_path is None
    assert list(tmp_path.iterdir()) == []
    failures = [
        record
        for record in get_application_log_records(caplog)
        if "event=request_failed" in record.message
        and "stage=admission_control" in record.message
    ]
    assert len(failures) == 1
    assert "reason=wait_timeout" in failures[0].message
    assert failures[0].request_id == "-"


def test_admission_reservation_and_active_slot_release_after_pipeline_outcomes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    admission = PipelineAdmission(
        PipelineAdmissionSettings(
            max_concurrency=1,
            max_waiting=0,
            wait_timeout_seconds=None,
        )
    )
    pipeline = FakePrescriptionPipeline()
    upload = UploadFile(
        filename="document.png",
        file=BytesIO(create_image_bytes()),
    )
    failure_upload = UploadFile(
        filename="document.png",
        file=BytesIO(create_image_bytes()),
    )

    async def run_request() -> None:
        assert await extract_prescription(upload, pipeline, admission) == (
            pipeline.result
        )
        assert admission.try_reserve()
        admission.release_reservation()

        pipeline.error = ValueError(
            "Duplicate labels for field 'patient_name' are not allowed."
        )
        with pytest.raises(HTTPException) as error:
            await extract_prescription(failure_upload, pipeline, admission)
        assert error.value.status_code == 422

        assert admission.try_reserve()
        admission.release_reservation()
        async with admission.active_slot():
            pass

    asyncio.run(run_request())

    assert upload.file.closed
    assert failure_upload.file.closed
    assert pipeline.processed_path is not None
    assert not pipeline.processed_path.exists()
    assert list(tmp_path.iterdir()) == []


def test_concurrent_http_requests_respect_active_pipeline_capacity(
    api_client: tuple[TestClient, FakePrescriptionPipeline],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    loop_admission = PipelineAdmission(
        PipelineAdmissionSettings(
            max_concurrency=1,
            max_waiting=1,
            wait_timeout_seconds=5,
        )
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        get_pipeline_admission,
        lambda: loop_admission,
    )

    first_started = Event()
    release_first = Event()
    second_started = Event()
    validation_lock = Lock()
    validation_count = 0
    pipeline_lock = Lock()
    active = 0
    maximum_active = 0
    process_count = 0
    result = FakePrescriptionPipeline().result

    class ConcurrentPipeline:
        def process(self, image_path: str | Path) -> PrescriptionExtraction:
            nonlocal active, maximum_active, process_count
            with pipeline_lock:
                process_count += 1
                current = process_count
                active += 1
                maximum_active = max(maximum_active, active)
            try:
                if current == 1:
                    first_started.set()
                    assert release_first.wait(timeout=5)
                else:
                    second_started.set()
            finally:
                with pipeline_lock:
                    active -= 1
            return result

    app.dependency_overrides[get_prescription_pipeline] = (
        lambda: ConcurrentPipeline()
    )
    original_validation = prescriptions._validate_image_content

    def signal_validation(image_path: Path) -> str:
        nonlocal validation_count
        image_format = original_validation(image_path)
        with validation_lock:
            validation_count += 1
            if validation_count == 2:
                second_validated.set()
        return image_format

    second_validated = Event()
    monkeypatch.setattr(
        prescriptions, "_validate_image_content", signal_validation
    )

    def submit_request() -> Response:
        return client.post(
            "/api/v1/prescriptions/extract",
            files={"file": ("document.png", create_image_bytes(), "image/png")},
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_response = executor.submit(submit_request)
        assert first_started.wait(timeout=5)
        second_response = executor.submit(submit_request)
        assert second_validated.wait(timeout=5)
        assert not second_started.is_set()
        release_first.set()
        responses = [first_response.result(), second_response.result()]

    assert [response.status_code for response in responses] == [200, 200]
    assert maximum_active == 1
    assert process_count == 2
    assert list(tmp_path.iterdir()) == []


def test_cancellation_while_waiting_releases_reservation_and_cleans_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    admission = PipelineAdmission(
        PipelineAdmissionSettings(
            max_concurrency=1,
            max_waiting=1,
            wait_timeout_seconds=5,
        )
    )
    upload = UploadFile(
        filename="document.png",
        file=BytesIO(create_image_bytes()),
    )
    async def run_cancellation() -> None:
        async with admission.active_slot():
            active_wait_started = asyncio.Event()
            original_active_slot = admission.active_slot

            @asynccontextmanager
            async def signal_waiting_request():
                active_wait_started.set()
                async with original_active_slot():
                    yield

            monkeypatch.setattr(
                admission, "active_slot", signal_waiting_request
            )
            request = asyncio.create_task(
                extract_prescription(
                    upload, FakePrescriptionPipeline(), admission
                )
            )
            await asyncio.wait_for(active_wait_started.wait(), timeout=5)
            await asyncio.sleep(0)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request

        assert admission.try_reserve()
        admission.release_reservation()

    asyncio.run(run_cancellation())

    assert upload.file.closed
    assert list(tmp_path.iterdir()) == []


def test_cancellation_during_pipeline_does_not_release_active_slot_early(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    admission = PipelineAdmission(
        PipelineAdmissionSettings(
            max_concurrency=1,
            max_waiting=1,
            wait_timeout_seconds=5,
        )
    )
    first_upload = UploadFile(
        filename="first.png",
        file=BytesIO(create_image_bytes()),
    )
    second_upload = UploadFile(
        filename="second.png",
        file=BytesIO(create_image_bytes()),
    )
    first_worker_started = asyncio.Event()
    release_first_worker = Event()
    second_slot_waiting = asyncio.Event()
    validation_count = 0
    pipeline_lock = Lock()
    active = 0
    maximum_active = 0
    process_count = 0
    result = FakePrescriptionPipeline().result
    loop: asyncio.AbstractEventLoop | None = None

    class BlockingPipeline:
        def process(self, image_path: str | Path) -> PrescriptionExtraction:
            nonlocal active, maximum_active, process_count
            with pipeline_lock:
                process_count += 1
                current = process_count
                active += 1
                maximum_active = max(maximum_active, active)

            if current == 1:
                assert loop is not None
                loop.call_soon_threadsafe(first_worker_started.set)
                assert release_first_worker.wait(timeout=5)

            with pipeline_lock:
                active -= 1
            return result

    async def run_cancellation() -> None:
        nonlocal loop
        loop = asyncio.get_running_loop()
        original_active_slot = admission.active_slot

        @asynccontextmanager
        async def signal_second_wait():
            nonlocal validation_count
            validation_count += 1
            if validation_count == 2:
                second_slot_waiting.set()
            async with original_active_slot():
                yield

        monkeypatch.setattr(admission, "active_slot", signal_second_wait)
        pipeline = BlockingPipeline()
        first_cancel_scope: list[anyio.CancelScope] = []
        first_request_finished = asyncio.Event()
        second_request_finished = asyncio.Event()

        async def first_request() -> None:
            with anyio.CancelScope() as cancel_scope:
                first_cancel_scope.append(cancel_scope)
                await extract_prescription(first_upload, pipeline, admission)
            first_request_finished.set()

        async def second_request() -> None:
            assert await extract_prescription(
                second_upload, pipeline, admission
            ) == result
            second_request_finished.set()

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(first_request)
            await asyncio.wait_for(first_worker_started.wait(), timeout=5)
            first_cancel_scope[0].cancel()
            await asyncio.sleep(0)
            assert not first_request_finished.is_set()

            task_group.start_soon(second_request)
            await asyncio.wait_for(second_slot_waiting.wait(), timeout=5)
            await asyncio.sleep(0)
            assert not second_request_finished.is_set()
            assert process_count == 1

            release_first_worker.set()
            await asyncio.wait_for(first_request_finished.wait(), timeout=5)
            await asyncio.wait_for(second_request_finished.wait(), timeout=5)

    asyncio.run(run_cancellation())

    assert first_upload.file.closed
    assert second_upload.file.closed
    assert maximum_active == 1
    assert process_count == 2
    assert list(tmp_path.iterdir()) == []
