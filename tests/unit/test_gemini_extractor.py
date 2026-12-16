"""Tests for Gemini prescription extraction without network access."""

from collections.abc import Callable
import json
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from google import genai
from google.genai import types
from pydantic import ValidationError

from app.llm import gemini_extractor
from app.llm.gemini_extractor import (
    EmptyGeminiResponseError,
    GeminiAPIError,
    GeminiPrescriptionExtractor,
    GeminiResponseJSONError,
    GeminiResponseValidationError,
    InvalidOCRInputError,
    MissingGeminiAPIKeyError,
)
from app.schemas.prescription import PrescriptionExtraction

OCR_TEXT = (
    "PATIENT NAME: JOHN DOE\n"
    "MEDICATION: PARACETAMOL\n"
    "DOSAGE: 500 MG"
)
VALID_RESPONSE = json.dumps(
    {
        "document_type": "prescription",
        "patient_name": "JOHN DOE",
        "medication": "PARACETAMOL",
        "dosage": "500 MG",
    }
)


def sdk_success_response(
    response_text: str = VALID_RESPONSE,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": response_text}],
                        "role": "model",
                    },
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "modelVersion": "test-model",
        },
    )


def sdk_error_response(status: int) -> httpx.Response:
    if status >= 500:
        error_status = "UNAVAILABLE"
    elif status == 429:
        error_status = "RESOURCE_EXHAUSTED"
    else:
        error_status = "PERMISSION_DENIED"
    return httpx.Response(
        status,
        json={
            "error": {
                "code": status,
                "message": "synthetic API failure",
                "status": error_status,
            }
        },
    )


@pytest.fixture
def sdk_extractor_factory(monkeypatch: pytest.MonkeyPatch):
    real_client_factory = genai.Client
    http_clients: list[httpx.Client] = []

    def build_extractor(
        response_handler: Callable[[httpx.Request], httpx.Response],
    ) -> tuple[GeminiPrescriptionExtractor, list[httpx.Request], dict[str, object]]:
        requests: list[httpx.Request] = []

        def tracked_handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return response_handler(request)

        http_client = httpx.Client(
            transport=httpx.MockTransport(tracked_handler)
        )
        http_clients.append(http_client)
        captured: dict[str, object] = {}

        def create_real_client(
            *,
            api_key: str,
            http_options: types.HttpOptions,
        ) -> genai.Client:
            captured["http_options"] = http_options
            transport_options = types.HttpOptions(
                retry_options=http_options.retry_options,
                httpx_client=http_client,
            )
            return real_client_factory(
                api_key=api_key,
                http_options=transport_options,
            )

        monkeypatch.setattr(gemini_extractor.genai, "Client", create_real_client)
        monkeypatch.setenv("GEMINI_API_KEY", "synthetic-test-api-key")
        extractor = GeminiPrescriptionExtractor(model_name="test-model")
        return extractor, requests, captured

    yield build_extractor

    for http_client in http_clients:
        http_client.close()


@pytest.fixture
def gemini_client() -> Mock:
    client = Mock()
    client.models.generate_content.return_value = SimpleNamespace(text=VALID_RESPONSE)
    return client


def extract_with_mocked_response(
    gemini_client: Mock,
    ocr_text: str,
    response_fields: dict[str, str | None],
) -> PrescriptionExtraction:
    response = {"document_type": "prescription", **response_fields}
    gemini_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(response)
    )
    return GeminiPrescriptionExtractor(client=gemini_client).extract(ocr_text)


def test_extract_returns_validated_prescription_and_sends_only_ocr_text(
    gemini_client: Mock,
) -> None:
    extractor = GeminiPrescriptionExtractor(client=gemini_client, model_name="test-model")

    result = extractor.extract(OCR_TEXT)

    assert isinstance(result, PrescriptionExtraction)
    assert result.patient_name == "JOHN DOE"
    assert result.medication == "PARACETAMOL"
    assert result.dosage == "500 MG"
    gemini_client.models.generate_content.assert_called_once()
    call = gemini_client.models.generate_content.call_args
    assert call.kwargs["model"] == "test-model"
    assert call.kwargs["contents"] == OCR_TEXT
    assert call.kwargs["config"].response_mime_type == "application/json"
    assert (
        call.kwargs["config"].response_schema
        == PrescriptionExtraction.model_json_schema()
    )
    system_instruction = call.kwargs["config"].system_instruction
    assert "exact labels, case-insensitively" in system_instruction
    assert "only the text after the colon on that same line" in system_instruction
    assert "more than once, return null for that field" in system_instruction
    assert "conflicting, or one occurrence is blank" in system_instruction


def test_conflicting_duplicate_patient_names_return_null(
    gemini_client: Mock,
) -> None:
    result = extract_with_mocked_response(
        gemini_client,
        "PATIENT NAME: SYNTHETIC PATIENT ALPHA\n"
        "PATIENT NAME: SYNTHETIC PATIENT BETA\n"
        "MEDICATION: PARACETAMOL\nDOSAGE: 500 MG",
        {
            "patient_name": None,
            "medication": "PARACETAMOL",
            "dosage": "500 MG",
        },
    )

    assert result.patient_name is None
    assert result.medication == "PARACETAMOL"
    assert result.dosage == "500 MG"


def test_identical_duplicate_medication_labels_return_null(
    gemini_client: Mock,
) -> None:
    result = extract_with_mocked_response(
        gemini_client,
        "PATIENT NAME: SYNTHETIC PATIENT GAMMA\n"
        "MEDICATION: CETIRIZINE\nMEDICATION: CETIRIZINE\nDOSAGE: 10 MG",
        {
            "patient_name": "SYNTHETIC PATIENT GAMMA",
            "medication": None,
            "dosage": "10 MG",
        },
    )

    assert result.patient_name == "SYNTHETIC PATIENT GAMMA"
    assert result.medication is None
    assert result.dosage == "10 MG"


def test_blank_and_populated_duplicate_dosage_return_null(
    gemini_client: Mock,
) -> None:
    result = extract_with_mocked_response(
        gemini_client,
        "PATIENT NAME: SYNTHETIC PATIENT DELTA\n"
        "MEDICATION: IBUPROFEN\nDOSAGE:\nDOSAGE: 200 MG",
        {
            "patient_name": "SYNTHETIC PATIENT DELTA",
            "medication": "IBUPROFEN",
            "dosage": None,
        },
    )

    assert result.patient_name == "SYNTHETIC PATIENT DELTA"
    assert result.medication == "IBUPROFEN"
    assert result.dosage is None


def test_blank_and_populated_duplicate_patient_name_return_null(
    gemini_client: Mock,
) -> None:
    result = extract_with_mocked_response(
        gemini_client,
        "PATIENT NAME:\nPATIENT NAME: SYNTHETIC PATIENT EPSILON\n"
        "MEDICATION: LORATADINE\nDOSAGE: 10 MG",
        {
            "patient_name": None,
            "medication": "LORATADINE",
            "dosage": "10 MG",
        },
    )

    assert result.patient_name is None
    assert result.medication == "LORATADINE"
    assert result.dosage == "10 MG"


def test_partial_or_extended_labels_are_not_recognized(
    gemini_client: Mock,
) -> None:
    result = extract_with_mocked_response(
        gemini_client,
        "PATIENT NAME HISTORY: SYNTHETIC PATIENT ZETA\n"
        "MEDICATIONS: NAPROXEN\nDOSAGE INFORMATION: 250 MG",
        {
            "patient_name": None,
            "medication": None,
            "dosage": None,
        },
    )

    assert result.patient_name is None
    assert result.medication is None
    assert result.dosage is None


def test_valid_fields_are_extracted_alongside_ambiguous_duplicate(
    gemini_client: Mock,
) -> None:
    result = extract_with_mocked_response(
        gemini_client,
        "PATIENT NAME: SYNTHETIC PATIENT ETA\n"
        "MEDICATION: AMOXICILLIN\nDOSAGE: 250 MG\nDOSAGE: 500 MG",
        {
            "patient_name": "SYNTHETIC PATIENT ETA",
            "medication": "AMOXICILLIN",
            "dosage": None,
        },
    )

    assert result.patient_name == "SYNTHETIC PATIENT ETA"
    assert result.medication == "AMOXICILLIN"
    assert result.dosage is None


def test_gemini_receives_normalized_alternative_labels(
    gemini_client: Mock,
) -> None:
    ocr_text = (
        "\tpatient: SYNTHETIC PATIENT GAMMA\r\n"
        "  dRuG \t:  AMOXICILLIN\r"
        "STRENGTH: 250 MG\n"
        "Narrative PATIENT: unchanged"
    )
    normalized_text = (
        "\tPATIENT NAME: SYNTHETIC PATIENT GAMMA\r\n"
        "  MEDICATION \t:  AMOXICILLIN\r"
        "DOSAGE: 250 MG\n"
        "Narrative PATIENT: unchanged"
    )

    result = extract_with_mocked_response(
        gemini_client,
        ocr_text,
        {
            "patient_name": "SYNTHETIC PATIENT GAMMA",
            "medication": "AMOXICILLIN",
            "dosage": "250 MG",
        },
    )

    assert result.patient_name == "SYNTHETIC PATIENT GAMMA"
    assert gemini_client.models.generate_content.call_args.kwargs["contents"] == (
        normalized_text
    )


@pytest.mark.parametrize(
    ("ocr_text", "normalized_text", "response_fields"),
    [
        (
            "PATIENT NAME: SYNTHETIC PATIENT ALPHA\n"
            "PATIENT: SYNTHETIC PATIENT BETA\n"
            "DRUG: AMOXICILLIN\nSTRENGTH: 250 MG",
            "PATIENT NAME: SYNTHETIC PATIENT ALPHA\n"
            "PATIENT NAME: SYNTHETIC PATIENT BETA\n"
            "MEDICATION: AMOXICILLIN\nDOSAGE: 250 MG",
            {
                "patient_name": None,
                "medication": "AMOXICILLIN",
                "dosage": "250 MG",
            },
        ),
        (
            "PATIENT: SYNTHETIC PATIENT GAMMA\n"
            "MEDICATION: CETIRIZINE\nDRUG: CETIRIZINE\n"
            "STRENGTH: 10 MG",
            "PATIENT NAME: SYNTHETIC PATIENT GAMMA\n"
            "MEDICATION: CETIRIZINE\nMEDICATION: CETIRIZINE\n"
            "DOSAGE: 10 MG",
            {
                "patient_name": "SYNTHETIC PATIENT GAMMA",
                "medication": None,
                "dosage": "10 MG",
            },
        ),
        (
            "PATIENT NAME: SYNTHETIC PATIENT DELTA\n"
            "DRUG: IBUPROFEN\nDOSAGE:\nSTRENGTH: 200 MG",
            "PATIENT NAME: SYNTHETIC PATIENT DELTA\n"
            "MEDICATION: IBUPROFEN\nDOSAGE:\nDOSAGE: 200 MG",
            {
                "patient_name": "SYNTHETIC PATIENT DELTA",
                "medication": "IBUPROFEN",
                "dosage": None,
            },
        ),
    ],
)
def test_gemini_duplicate_aliases_leave_other_fields_extractable(
    gemini_client: Mock,
    ocr_text: str,
    normalized_text: str,
    response_fields: dict[str, str | None],
) -> None:
    result = extract_with_mocked_response(
        gemini_client,
        ocr_text,
        response_fields,
    )

    for field, expected_value in response_fields.items():
        assert getattr(result, field) == expected_value
    assert gemini_client.models.generate_content.call_args.kwargs["contents"] == (
        normalized_text
    )


def test_missing_api_key_raises_explicit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(MissingGeminiAPIKeyError, match="GEMINI_API_KEY"):
        GeminiPrescriptionExtractor()


@pytest.mark.parametrize("ocr_text", ["", " \t\r\n "])
def test_empty_ocr_input_is_rejected_without_calling_gemini(
    gemini_client: Mock, ocr_text: str
) -> None:
    extractor = GeminiPrescriptionExtractor(client=gemini_client)

    with pytest.raises(InvalidOCRInputError):
        extractor.extract(ocr_text)

    gemini_client.models.generate_content.assert_not_called()


def test_non_string_ocr_input_is_rejected(gemini_client: Mock) -> None:
    extractor = GeminiPrescriptionExtractor(client=gemini_client)

    with pytest.raises(InvalidOCRInputError):
        extractor.extract(None)  # type: ignore[arg-type]

    gemini_client.models.generate_content.assert_not_called()


def test_gemini_api_failure_is_wrapped_and_chained(gemini_client: Mock) -> None:
    from google.genai.errors import APIError

    api_error = APIError(503, {"message": "service unavailable"})
    gemini_client.models.generate_content.side_effect = api_error
    extractor = GeminiPrescriptionExtractor(client=gemini_client)

    with pytest.raises(GeminiAPIError) as raised:
        extractor.extract(OCR_TEXT)

    assert raised.value.__cause__ is api_error
    assert raised.value.failure_category == "api_server_error"
    assert raised.value.http_status == 503


def test_http_transport_failure_is_wrapped_and_chained(
    gemini_client: Mock,
) -> None:
    transport_error = httpx.ConnectError("connection failed")
    gemini_client.models.generate_content.side_effect = transport_error
    extractor = GeminiPrescriptionExtractor(client=gemini_client)

    with pytest.raises(GeminiAPIError) as raised:
        extractor.extract(OCR_TEXT)

    assert raised.value.__cause__ is transport_error
    assert raised.value.failure_category == "transport_connection_error"
    assert raised.value.http_status is None


def test_real_sdk_client_uses_bounded_retry_configuration(
    sdk_extractor_factory,
) -> None:
    extractor, _, captured = sdk_extractor_factory(
        lambda request: sdk_success_response()
    )

    extractor.extract(OCR_TEXT)

    options = captured["http_options"]
    assert isinstance(options, types.HttpOptions)
    retry_options = options.retry_options
    assert retry_options is not None
    assert retry_options.attempts == 3
    assert retry_options.initial_delay == 1.0
    assert retry_options.max_delay == 4.0
    assert retry_options.exp_base == 2.0
    assert retry_options.jitter == 1.0
    assert retry_options.http_status_codes == [408, 500, 502, 503, 504]


def test_sdk_retries_503_then_succeeds_within_attempt_limit(
    sdk_extractor_factory,
) -> None:
    responses = [sdk_error_response(503), sdk_success_response()]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    extractor, requests, _ = sdk_extractor_factory(handler)

    result = extractor.extract(OCR_TEXT)

    assert result.patient_name == "JOHN DOE"
    assert len(requests) == 2
    assert len(requests) <= 3


def test_sdk_stops_after_three_503_requests_with_diagnostics(
    sdk_extractor_factory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="google_genai._api_client")
    extractor, requests, _ = sdk_extractor_factory(
        lambda request: sdk_error_response(503)
    )

    with pytest.raises(GeminiAPIError) as raised:
        extractor.extract(OCR_TEXT)

    assert len(requests) == 3
    assert raised.value.failure_category == "api_server_error"
    assert raised.value.http_status == 503
    assert raised.value.__cause__ is not None
    assert "synthetic API failure" not in caplog.text
    assert "synthetic-test-api-key" not in caplog.text


@pytest.mark.parametrize("status", [403, 429])
def test_sdk_does_not_retry_permanent_client_errors(
    sdk_extractor_factory,
    status: int,
) -> None:
    extractor, requests, _ = sdk_extractor_factory(
        lambda request: sdk_error_response(status)
    )

    with pytest.raises(GeminiAPIError) as raised:
        extractor.extract(OCR_TEXT)

    assert len(requests) == 1
    assert raised.value.failure_category == "api_client_error"
    assert raised.value.http_status == status


def test_sdk_retries_connection_failure_then_succeeds(
    sdk_extractor_factory,
) -> None:
    requests_seen = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests_seen
        requests_seen += 1
        if requests_seen == 1:
            raise httpx.ConnectError("synthetic connection failure", request=request)
        return sdk_success_response()

    extractor, requests, _ = sdk_extractor_factory(handler)

    result = extractor.extract(OCR_TEXT)

    assert result.patient_name == "JOHN DOE"
    assert len(requests) == 2


def test_sdk_stops_after_three_connection_failures_with_diagnostics(
    sdk_extractor_factory,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("synthetic connection failure", request=request)

    extractor, requests, _ = sdk_extractor_factory(handler)

    with pytest.raises(GeminiAPIError) as raised:
        extractor.extract(OCR_TEXT)

    assert len(requests) == 3
    assert len(requests) <= 3
    assert raised.value.failure_category == "transport_connection_error"
    assert raised.value.http_status is None
    assert isinstance(raised.value.__cause__, httpx.ConnectError)


@pytest.mark.parametrize(
    ("response_text", "expected_error"),
    [
        ("not JSON", GeminiResponseJSONError),
        (json.dumps({"document_type": "clinical_form"}), GeminiResponseValidationError),
    ],
)
def test_invalid_model_output_does_not_trigger_http_retries(
    sdk_extractor_factory,
    response_text: str,
    expected_error: type[Exception],
) -> None:
    extractor, requests, _ = sdk_extractor_factory(
        lambda request: sdk_success_response(response_text)
    )

    with pytest.raises(expected_error):
        extractor.extract(OCR_TEXT)

    assert len(requests) == 1


@pytest.mark.parametrize("response_text", [None, "", " \n "])
def test_empty_model_response_raises_explicit_error(
    gemini_client: Mock, response_text: str | None
) -> None:
    gemini_client.models.generate_content.return_value = SimpleNamespace(
        text=response_text
    )
    extractor = GeminiPrescriptionExtractor(client=gemini_client)

    with pytest.raises(EmptyGeminiResponseError):
        extractor.extract(OCR_TEXT)


def test_malformed_json_raises_explicit_error(gemini_client: Mock) -> None:
    gemini_client.models.generate_content.return_value = SimpleNamespace(
        text='{"document_type":'
    )
    extractor = GeminiPrescriptionExtractor(client=gemini_client)

    with pytest.raises(GeminiResponseJSONError):
        extractor.extract(OCR_TEXT)


@pytest.mark.parametrize(
    "response_data",
    [
        {"document_type": "clinical_form"},
        {"document_type": "prescription", "patient_name": ""},
        {"patient_name": "JOHN DOE"},
    ],
)
def test_invalid_schema_output_raises_explicit_error(
    gemini_client: Mock, response_data: dict[str, object]
) -> None:
    gemini_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(response_data)
    )
    extractor = GeminiPrescriptionExtractor(client=gemini_client)

    with pytest.raises(GeminiResponseValidationError) as raised:
        extractor.extract(OCR_TEXT)

    assert isinstance(raised.value.__cause__, ValidationError)


def test_model_name_can_be_configured_from_environment(
    monkeypatch: pytest.MonkeyPatch, gemini_client: Mock
) -> None:
    monkeypatch.setenv("GEMINI_MODEL", "configured-model")
    extractor = GeminiPrescriptionExtractor(client=gemini_client)

    extractor.extract(OCR_TEXT)

    assert gemini_client.models.generate_content.call_args.kwargs["model"] == (
        "configured-model"
    )
